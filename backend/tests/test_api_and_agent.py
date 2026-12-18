from datetime import datetime, timezone

from fastapi.testclient import TestClient

from app.agent.linkedin_agent import (
    AgentBusy,
    LinkedInAgent,
    _extract_job_id,
    build_linkedin_search_url,
    clean_description,
    detect_challenge,
    parse_job_id_input,
    parse_location,
    parse_title_company,
)
from app.db.database import Database
from app.main import create_app
from app.models.config import SearchProfile, SessionStatus
from app.models.job import JobListing, VisaClassification, VisaStatus
from app.settings import settings


def test_detect_challenge_by_url_and_text():
    assert detect_challenge("https://www.linkedin.com/checkpoint/challenge/123", "") is not None
    assert detect_challenge("https://www.linkedin.com/jobs/", "Let's do a quick security check") is not None
    assert detect_challenge("https://www.linkedin.com/jobs/", "Are you a human?") is not None
    assert detect_challenge("https://www.linkedin.com/jobs/view/999/", "Senior Python Developer") is None


def test_extract_job_id_from_both_linkedin_layouts():
    assert _extract_job_id("https://www.linkedin.com/jobs/view/4503477744/?trackingId=x") == "4503477744"
    assert (
        _extract_job_id("https://www.linkedin.com/jobs/search-results/?currentJobId=4503916026&keywords=SWE")
        == "4503916026"
    )
    assert _extract_job_id("job-card-component-ref-4502441948") == "4502441948"
    assert _extract_job_id("074bee14-e413-4e49-8981-d2f489900342") is None
    assert _extract_job_id("https://www.linkedin.com/jobs/") is None


def test_parse_job_id_input_accepts_links_and_bare_ids():
    assert parse_job_id_input("  4503477744 ") == "4503477744"
    assert parse_job_id_input("https://www.linkedin.com/jobs/view/4503477744/?refId=abc") == "4503477744"
    assert parse_job_id_input("https://www.linkedin.com/jobs/collections/recommended/?currentJobId=4502441948") == "4502441948"
    assert parse_job_id_input("https://example.com/not-a-job") is None
    assert parse_job_id_input("") is None


# Text shaped like LinkedIn's new job page (body innerText), captured 2026-12.
NEW_LAYOUT_BODY = """0 notifications
Skip to main content
Home
Jobs
RapidSOS
Senior Software Engineer, AI
United States · 15 hours ago · Over 100 people clicked apply
Remote
Full-time
Apply
About the job
In the time it takes you to read this job description, RapidSOS will have handled ~1,380 emergencies.
We are unable to sponsor H-1B visas for this role.
Set alert for similar jobs
About the company
RapidSOS builds emergency response technology.
"""


def test_parse_title_company_from_document_title():
    assert parse_title_company("Senior Software Engineer, AI | RapidSOS | LinkedIn") == (
        "Senior Software Engineer, AI",
        "RapidSOS",
    )
    assert parse_title_company("(3) Data Engineer | Acme Corp | LinkedIn") == ("Data Engineer", "Acme Corp")
    assert parse_title_company("LinkedIn") == (None, None)
    assert parse_title_company("") == (None, None)


def test_parse_location_after_title_line():
    assert parse_location(NEW_LAYOUT_BODY, "Senior Software Engineer, AI") == "United States"
    assert parse_location(NEW_LAYOUT_BODY, "Some Other Role") is None
    assert parse_location(NEW_LAYOUT_BODY, None) is None


def test_clean_description_prefers_about_block_then_body():
    about = "About the job\nWe sponsor H-1B visas.\nPython, AWS.\n… more"
    assert clean_description(about, NEW_LAYOUT_BODY) == "We sponsor H-1B visas.\nPython, AWS."

    from_body = clean_description("", NEW_LAYOUT_BODY)
    assert from_body.startswith("In the time it takes you")
    assert "unable to sponsor H-1B" in from_body
    assert "About the company" not in from_body
    assert "Skip to main content" not in from_body

    assert clean_description("", "no description here") is None


def test_build_linkedin_search_url():
    profile = SearchProfile(
        id=1,
        name="Dallas SWE",
        keywords="Python Engineer",
        location="Dallas, Texas, United States",
        work_modes=["onsite", "hybrid"],
        experience_levels=["associate", "mid_senior"],
        posted_within_hours=24,
        enabled=True,
    )
    url = build_linkedin_search_url(profile)
    assert "keywords=Python+Engineer" in url
    assert "f_TPR=r86400" in url
    assert "f_WT=1,3" in url
    assert "f_E=3,4" in url


def test_api_jobs_config_and_session_resume(tmp_path):
    db_path = tmp_path / "test_jobs.db"
    app = create_app(db_path=db_path, enable_scheduler=False)
    headers = {"X-API-Key": settings.api_key}

    # Seed one GREEN and one RED job directly
    db = Database(db_path=db_path)
    now = datetime.now(timezone.utc)
    db.upsert_job(
        JobListing(
            job_id="1001",
            title="Python Engineer",
            company="VisaFriendly LLC",
            location="Dallas, TX",
            job_url="https://www.linkedin.com/jobs/view/1001/",
            description="H1B sponsorship available.",
            visa_classification=VisaClassification(
                status=VisaStatus.GREEN,
                confidence=0.95,
                evidence_quote="H1B sponsorship available",
                reason="Explicitly offers sponsorship",
                method="rules",
            ),
            discovered_at=now,
            updated_at=now,
        )
    )
    db.update_session_state(SessionStatus.CHALLENGE_REQUIRED, "Human check triggered")
    db.close()

    with TestClient(app) as client:
        # Unauthorized without API key
        assert client.get("/api/jobs").status_code == 401

        # Filter GREEN jobs
        resp = client.get("/api/jobs?visa_status=GREEN", headers=headers)
        assert resp.status_code == 200
        jobs = resp.json()
        assert len(jobs) == 1
        assert jobs[0]["job_id"] == "1001"

        # Config masks API key
        cfg_resp = client.get("/api/config", headers=headers)
        assert cfg_resp.status_code == 200
        assert cfg_resp.json()["llm_api_key"] is None

        # Session status & resume
        sess_resp = client.get("/api/session/status", headers=headers)
        assert sess_resp.json()["status"] == "CHALLENGE_REQUIRED"

        resume_resp = client.post("/api/session/resume", headers=headers)
        assert resume_resp.status_code == 200
        assert resume_resp.json()["status"] == "ACTIVE"


def test_trigger_scan_runs_in_background(tmp_path, monkeypatch):
    calls = []

    async def fake_run_scan(self):
        calls.append("ran")

    monkeypatch.setattr(LinkedInAgent, "run_scan", fake_run_scan)
    app = create_app(db_path=tmp_path / "scan.db", enable_scheduler=False)
    headers = {"X-API-Key": settings.api_key}

    with TestClient(app) as client:
        resp = client.post("/api/agent/run", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["started"] is True

    assert calls == ["ran"]


def _sample_job(job_id="4503477744", status=VisaStatus.GREEN):
    now = datetime.now(timezone.utc)
    return JobListing(
        job_id=job_id,
        title="Senior Software Engineer, AI",
        company="RapidSOS",
        location="United States",
        job_url=f"https://www.linkedin.com/jobs/view/{job_id}/",
        description="We sponsor H-1B visas.",
        visa_classification=VisaClassification(
            status=status, confidence=0.9, evidence_quote="We sponsor H-1B visas.", reason="Offers sponsorship", method="rules"
        ),
        discovered_at=now,
        updated_at=now,
    )


def test_analyze_job_endpoint(tmp_path, monkeypatch):
    seen_ids = []

    async def fake_analyze(self, job_id):
        seen_ids.append(job_id)
        return _sample_job(job_id)

    monkeypatch.setattr(LinkedInAgent, "analyze_job", fake_analyze)
    app = create_app(db_path=tmp_path / "adhoc.db", enable_scheduler=False)
    headers = {"X-API-Key": settings.api_key}

    with TestClient(app) as client:
        resp = client.post(
            "/api/jobs/analyze",
            headers=headers,
            json={"url": "https://www.linkedin.com/jobs/search-results/?currentJobId=4503477744&keywords=x"},
        )
        assert resp.status_code == 200
        assert resp.json()["visa_classification"]["status"] == "GREEN"
        assert seen_ids == ["4503477744"]

        bad = client.post("/api/jobs/analyze", headers=headers, json={"url": "https://example.com/hello"})
        assert bad.status_code == 422
        assert "job id" in bad.json()["detail"]

        assert client.post("/api/jobs/analyze", json={"url": "123456789"}).status_code == 401


def test_analyze_job_endpoint_when_busy(tmp_path, monkeypatch):
    async def busy(self, job_id):
        raise AgentBusy("A scan is running.")

    monkeypatch.setattr(LinkedInAgent, "analyze_job", busy)
    app = create_app(db_path=tmp_path / "busy.db", enable_scheduler=False)

    with TestClient(app) as client:
        resp = client.post("/api/jobs/analyze", headers={"X-API-Key": settings.api_key}, json={"url": "4503477744"})
        assert resp.status_code == 409
        assert "scan is running" in resp.json()["detail"]


def test_agent_status_reports_activity_and_next_run(tmp_path):
    app = create_app(db_path=tmp_path / "status.db", enable_scheduler=True)
    headers = {"X-API-Key": settings.api_key}

    with TestClient(app) as client:
        body = client.get("/api/agent/status", headers=headers).json()
        assert body["is_scanning"] is False
        assert body["activity"] is None
        assert body["scan_interval_minutes"] == 180
        next_run = datetime.fromisoformat(body["next_run_at"])
        minutes_away = (next_run - datetime.now(timezone.utc)).total_seconds() / 60
        assert 170 < minutes_away <= 180
