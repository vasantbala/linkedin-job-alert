import asyncio
import logging
import os
import random
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote_plus

from app.classifiers.pipeline import ClassifierPipeline
from app.db.database import Database
from app.models.config import SearchProfile, SessionStatus, SystemConfig
from app.models.job import JobListing, UserJobState
from app.services.notifier import Notifier
from app.settings import settings

logger = logging.getLogger(__name__)

WORK_MODE_CODES = {"onsite": "1", "remote": "2", "hybrid": "3"}
EXPERIENCE_CODES = {
    "internship": "1",
    "entry": "2",
    "associate": "3",
    "mid_senior": "4",
    "director": "5",
    "executive": "6",
}

CHALLENGE_URL_MARKERS = (
    "/checkpoint/challenge",
    "/checkpoint/lg/",
    "/uas/login",
    "/authwall",
)

CHALLENGE_TEXT_MARKERS = (
    "are you a human",
    "let's do a quick security check",
    "quick verification",
    "unusual activity",
    "sign in to view",
)


def detect_challenge(url: str, body_text: str) -> Optional[str]:
    """Return a challenge reason if LinkedIn is prompting for login or human verification."""
    lower_url = (url or "").lower()
    for marker in CHALLENGE_URL_MARKERS:
        if marker in lower_url:
            return f"LinkedIn redirected to {marker}"

    lower_body = (body_text or "").lower()
    for phrase in CHALLENGE_TEXT_MARKERS:
        if phrase in lower_body:
            return f"LinkedIn verification prompt detected ('{phrase}')"

    return None


def build_linkedin_search_url(profile: SearchProfile) -> str:
    """Build a LinkedIn Jobs search URL from a configurable SearchProfile."""
    params = [
        f"keywords={quote_plus(profile.keywords)}",
        f"location={quote_plus(profile.location)}",
        f"f_TPR=r{profile.posted_within_hours * 3600}",
        "sortBy=DD",
    ]
    wt = [WORK_MODE_CODES[m] for m in profile.work_modes if m in WORK_MODE_CODES]
    if wt:
        params.append(f"f_WT={','.join(wt)}")
    exp = [EXPERIENCE_CODES[e] for e in profile.experience_levels if e in EXPERIENCE_CODES]
    if exp:
        params.append(f"f_E={','.join(exp)}")

    return f"https://www.linkedin.com/jobs/search/?{'&'.join(params)}"


# LinkedIn has served two search layouts: the classic one (job links to /jobs/view/<id>)
# and the newer /jobs/search-results page, where cards carry the id in a
# componentkey="job-card-component-ref-<id>" attribute and links use ?currentJobId=<id>.
JOB_CARD_SELECTOR = (
    "a[href*='/jobs/view/'], "
    "a[href*='currentJobId='], "
    "[componentkey^='job-card-component-ref-']"
)

JOB_ID_PATTERNS = (
    re.compile(r"/jobs/view/(\d+)"),
    re.compile(r"[?&]currentJobId=(\d+)"),
    re.compile(r"job-card-component-ref-(\d+)"),
)


def _extract_job_id(value: str) -> Optional[str]:
    """Pull a LinkedIn job id from an href or a job-card componentkey."""
    for pattern in JOB_ID_PATTERNS:
        match = pattern.search(value or "")
        if match:
            return match.group(1)
    return None


def parse_job_id_input(value: str) -> Optional[str]:
    """Accept a LinkedIn job link (any layout) or a bare numeric job id."""
    value = (value or "").strip()
    if re.fullmatch(r"\d{6,}", value):
        return value
    return _extract_job_id(value)


# --- Job detail page parsing -------------------------------------------------
# The newer LinkedIn job page has no <h1> and uses hashed class names, so we read
# stable signals instead: the document title ("Role | Company | LinkedIn"), the
# "Role" line followed by "Location · posted ago · ..." in the top card, and the
# block under the "About the job" heading.

_NOTIFICATION_PREFIX = re.compile(r"^\(\d+\+?\)\s*")
_ABOUT_HEADING = re.compile(r"^\s*about the job\s*", re.IGNORECASE)
_TRAILING_MORE = re.compile(r"\s*(?:…\s*more|(?:show|see) more)\s*$", re.IGNORECASE)
_DESCRIPTION_END_MARKERS = ("Set alert for similar jobs", "About the company", "More jobs")

ABOUT_JOB_JS = """() => {
  const heading = [...document.querySelectorAll('h1, h2, h3')]
    .find(e => /^about the job$/i.test(e.innerText.trim()));
  if (!heading) return '';
  let el = heading;
  for (let i = 0; i < 5 && el.parentElement; i++) {
    el = el.parentElement;
    if (el.innerText.length > heading.innerText.length + 200) return el.innerText;
  }
  return '';
}"""


def parse_title_company(doc_title: str) -> Tuple[Optional[str], Optional[str]]:
    """'(3) Senior SWE | Acme | LinkedIn' -> ('Senior SWE', 'Acme')."""
    cleaned = _NOTIFICATION_PREFIX.sub("", (doc_title or "").strip())
    parts = [p.strip() for p in cleaned.split("|") if p.strip()]
    if parts and parts[-1].lower() == "linkedin":
        parts = parts[:-1]
    title = parts[0] if parts else None
    company = parts[1] if len(parts) > 1 else None
    return title, company


def parse_location(body_text: str, title: Optional[str]) -> Optional[str]:
    """Find 'Location · 15 hours ago · ...' on the line(s) right after the job title."""
    if not title:
        return None
    lines = [line.strip() for line in (body_text or "").splitlines() if line.strip()]
    for i, line in enumerate(lines):
        if line == title.strip():
            for nxt in lines[i + 1 : i + 4]:
                if "·" in nxt:
                    return nxt.split("·")[0].strip() or None
    return None


def clean_description(about_text: str, body_text: str) -> Optional[str]:
    """Return the job description from the 'About the job' block (or the page body)."""
    text = (about_text or "").strip()
    if not text:
        body = body_text or ""
        idx = body.lower().find("about the job")
        if idx == -1:
            return None
        text = body[idx:]
        for marker in _DESCRIPTION_END_MARKERS:
            cut = text.find(marker)
            if cut > 0:
                text = text[:cut]
    text = _ABOUT_HEADING.sub("", text, count=1)
    text = _TRAILING_MORE.sub("", text).strip()
    return text or None


class ChallengeDetected(Exception):
    """LinkedIn asked for login or human verification; the session is now paused."""


class AgentBusy(Exception):
    """The shared browser profile is in use by a scan or another job check."""


@dataclass
class ScanSummary:
    scanned_profiles: int = 0
    new_jobs_found: int = 0
    green_count: int = 0
    amber_count: int = 0
    red_count: int = 0
    aborted_reason: Optional[str] = None


class LinkedInAgent:
    """Private Playwright browser agent with Challenge Guard and Raspberry Pi RAM discipline."""

    def __init__(
        self,
        db: Database,
        pipeline: Optional[ClassifierPipeline] = None,
        notifier: Optional[Notifier] = None,
        profile_dir: Optional[Path] = None,
    ) -> None:
        self.db = db
        self.pipeline = pipeline or ClassifierPipeline()
        self.notifier = notifier or Notifier()
        self.profile_dir = Path(profile_dir or settings.browser_profile_dir)
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        # One lock guards the persistent browser profile: Chromium cannot open the same
        # user_data_dir twice, so scans and ad-hoc job checks take turns.
        self._running_lock = asyncio.Lock()
        self.is_scanning = False
        # Live progress for the dashboard; None when idle.
        self.activity: Optional[Dict[str, Any]] = None

    def _set_activity(self, **fields: Any) -> None:
        if self.activity is None:
            self.activity = {}
        self.activity.update(fields)

    async def open_browser_for_login(self) -> None:
        """Open LinkedIn in the persistent noVNC Chromium profile so the user can log in/solve checks."""
        from playwright.async_api import async_playwright

        os.environ.setdefault("DISPLAY", settings.display)
        async with async_playwright() as p:
            context = await p.chromium.launch_persistent_context(
                user_data_dir=str(self.profile_dir),
                headless=False,
                args=["--no-sandbox", "--disable-dev-shm-usage"],
            )
            page = context.pages[0] if context.pages else await context.new_page()
            await page.goto("https://www.linkedin.com/login", wait_until="domcontentloaded")
            # Keep browser open up to 5 minutes for user interaction via noVNC
            for _ in range(60):
                if "linkedin.com/feed" in page.url or "linkedin.com/jobs" in page.url:
                    self.db.update_session_state(
                        SessionStatus.ACTIVE,
                        "LinkedIn session verified via noVNC.",
                    )
                    break
                await asyncio.sleep(5)
            await context.close()

    async def run_scan(self) -> ScanSummary:
        if self._running_lock.locked():
            return ScanSummary(aborted_reason="Scan already in progress")

        async with self._running_lock:
            self.is_scanning = True
            self.activity = {
                "kind": "scan",
                "started_at": datetime.now(timezone.utc).isoformat(),
                "profile": None,
                "jobs_processed": 0,
                "jobs_found": 0,
                "current_job": None,
            }
            try:
                return await self._execute_scan()
            finally:
                self.is_scanning = False
                self.activity = None

    async def analyze_job(self, job_id: str) -> JobListing:
        """Open one LinkedIn job by id, classify it, store it, and return it.

        Raises AgentBusy if a scan or another check is using the browser, and
        ChallengeDetected if LinkedIn wants login / human verification.
        """
        if self._running_lock.locked():
            raise AgentBusy("A scan or another job check is running. Try again when it finishes.")

        async with self._running_lock:
            self.activity = {
                "kind": "job_check",
                "started_at": datetime.now(timezone.utc).isoformat(),
                "current_job": job_id,
            }
            try:
                config: SystemConfig = self.db.get_system_config()
                from playwright.async_api import async_playwright

                os.environ.setdefault("DISPLAY", settings.display)
                async with async_playwright() as p:
                    context = await p.chromium.launch_persistent_context(
                        user_data_dir=str(self.profile_dir),
                        headless=settings.headless,
                        args=["--no-sandbox", "--disable-dev-shm-usage"],
                    )
                    try:
                        page = context.pages[0] if context.pages else await context.new_page()
                        existing = self.db.get_job(job_id)
                        return await self._process_job(
                            page,
                            job_id,
                            config,
                            search_profile_id=existing.search_profile_id if existing else None,
                            default_location=existing.location if existing else "Unknown",
                        )
                    finally:
                        await context.close()
            finally:
                self.activity = None

    async def _process_job(
        self,
        page,
        jid: str,
        config: SystemConfig,
        search_profile_id: Optional[int],
        default_location: str,
    ) -> JobListing:
        """Open a job page, extract its details, classify it, and upsert it."""
        job_url = f"https://www.linkedin.com/jobs/view/{jid}/"
        await page.goto(job_url, wait_until="domcontentloaded", timeout=30000)
        try:
            await page.wait_for_selector("text=About the job", timeout=10000)
        except Exception:
            pass  # Old layout or slow page: fall back to selectors / body text below
        await asyncio.sleep(random.uniform(2.0, 4.5))

        detail_body = await page.inner_text("body")
        challenge = detect_challenge(page.url, detail_body)
        if challenge:
            await self._handle_challenge(config, challenge)
            raise ChallengeDetected(challenge)

        doc_title, doc_company = parse_title_company(await page.title())
        title = doc_title or await self._safe_text(page, "h1", default="Unknown Role")
        company = doc_company or await self._safe_text(
            page,
            ".job-details-jobs-unified-top-card__company-name, a[href*='/company/']",
            default="Unknown Company",
        )
        location = parse_location(detail_body, title) or await self._safe_text(
            page,
            ".job-details-jobs-unified-top-card__primary-description-container",
            default=default_location,
        )
        try:
            about_text = await page.evaluate(ABOUT_JOB_JS)
        except Exception:
            about_text = ""
        description = clean_description(about_text, detail_body) or await self._safe_text(
            page,
            ".jobs-description__content, #job-details",
            default=detail_body[:5000],
        )

        visa_cls, skill_cls = await self.pipeline.run(
            title=title,
            company=company,
            description=description,
            config=config,
        )

        now = datetime.now(timezone.utc)
        job = JobListing(
            job_id=jid,
            title=title.strip(),
            company=company.strip(),
            location=location.strip(),
            job_url=job_url,
            description=description.strip(),
            search_profile_id=search_profile_id,
            visa_classification=visa_cls,
            skill_classification=skill_cls,
            user_state=UserJobState.NEW,
            discovered_at=now,
            updated_at=now,
        )
        # Upsert keeps user_state, notes and discovered_at of an existing row.
        self.db.upsert_job(job)
        return self.db.get_job(jid) or job

    async def _execute_scan(self) -> ScanSummary:
        session = self.db.get_session_state()
        if session.status == SessionStatus.CHALLENGE_REQUIRED:
            return ScanSummary(
                aborted_reason="Paused: human verification required in noVNC."
            )

        profiles = self.db.list_search_profiles(only_enabled=True)
        if not profiles:
            return ScanSummary(aborted_reason="No enabled search profiles.")

        config: SystemConfig = self.db.get_system_config()
        known_ids = self.db.get_known_job_ids()
        summary = ScanSummary()

        from playwright.async_api import async_playwright

        os.environ.setdefault("DISPLAY", settings.display)
        async with async_playwright() as p:
            context = await p.chromium.launch_persistent_context(
                user_data_dir=str(self.profile_dir),
                headless=settings.headless,
                args=["--no-sandbox", "--disable-dev-shm-usage"],
            )
            try:
                page = context.pages[0] if context.pages else await context.new_page()

                for profile in profiles:
                    if summary.new_jobs_found >= config.max_jobs_per_scan:
                        break

                    summary.scanned_profiles += 1
                    search_url = build_linkedin_search_url(profile)
                    await page.goto(search_url, wait_until="domcontentloaded", timeout=30000)
                    await asyncio.sleep(random.uniform(2.5, 4.5))

                    body_text = await page.inner_text("body")
                    challenge = detect_challenge(page.url, body_text)
                    if challenge:
                        await self._handle_challenge(config, challenge)
                        summary.aborted_reason = challenge
                        return summary

                    # The job list renders after the page shell; wait for cards to appear.
                    try:
                        await page.wait_for_selector(JOB_CARD_SELECTOR, timeout=15000)
                    except Exception:
                        logger.info("No job cards found for profile %r", profile.name)

                    # Collect job ids from links and job cards (both LinkedIn layouts)
                    card_values = await page.eval_on_selector_all(
                        JOB_CARD_SELECTOR,
                        "els => els.map(e => e.getAttribute('href') || e.getAttribute('componentkey') || '')",
                    )

                    candidate_ids: List[str] = []
                    seen_in_batch = set()
                    for value in card_values:
                        jid = _extract_job_id(value)
                        if jid and jid not in known_ids and jid not in seen_in_batch:
                            seen_in_batch.add(jid)
                            candidate_ids.append(jid)

                    self._set_activity(
                        profile=profile.name,
                        jobs_found=self.activity.get("jobs_found", 0) + len(candidate_ids),
                    )

                    for jid in candidate_ids:
                        if summary.new_jobs_found >= config.max_jobs_per_scan:
                            break

                        self._set_activity(current_job=jid)
                        try:
                            job = await self._process_job(
                                page,
                                jid,
                                config,
                                search_profile_id=profile.id,
                                default_location=profile.location,
                            )
                        except ChallengeDetected as exc:
                            summary.aborted_reason = str(exc)
                            return summary

                        known_ids.add(jid)
                        summary.new_jobs_found += 1
                        self._set_activity(jobs_processed=summary.new_jobs_found)

                        status_val = job.visa_classification.status.value
                        if status_val == "GREEN":
                            summary.green_count += 1
                        elif status_val == "AMBER":
                            summary.amber_count += 1
                        elif status_val == "RED":
                            summary.red_count += 1

                        if status_val in config.notify_on_statuses:
                            await self.notifier.send_job_alert(
                                config.notify_webhook_url, job
                            )

                self.db.update_session_state(
                    SessionStatus.ACTIVE,
                    f"Last scan complete: {summary.new_jobs_found} new jobs.",
                    mark_scan_success=True,
                )
                return summary
            finally:
                # Always close browser to free Raspberry Pi RAM between scans
                await context.close()

    async def _handle_challenge(self, config: SystemConfig, reason: str) -> None:
        logger.warning("Challenge Guard triggered: %s", reason)
        self.db.update_session_state(SessionStatus.CHALLENGE_REQUIRED, reason)
        await self.notifier.send_challenge_alert(
            config.notify_webhook_url, settings.novnc_url, reason
        )

    @staticmethod
    async def _safe_text(page, selector: str, default: str = "") -> str:
        try:
            el = await page.query_selector(selector)
            if el:
                txt = await el.inner_text()
                if txt and txt.strip():
                    return txt.strip()
        except Exception:
            pass
        return default
