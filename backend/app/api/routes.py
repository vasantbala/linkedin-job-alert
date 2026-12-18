from dataclasses import asdict
from datetime import datetime
from typing import Callable, List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Query, status
from pydantic import BaseModel

from app.agent.linkedin_agent import (
    AgentBusy,
    ChallengeDetected,
    LinkedInAgent,
    parse_job_id_input,
)
from app.db.database import Database
from app.models.config import (
    SearchProfile,
    SearchProfileCreate,
    SessionState,
    SessionStatus,
    SystemConfig,
)
from app.models.job import JobListing, JobUpdateRequest, UserJobState, VisaStatus
from app.settings import settings


class AnalyzeJobRequest(BaseModel):
    url: str  # LinkedIn job link (any layout) or a bare job id


def verify_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    if x_api_key != settings.api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header",
        )


def create_router(
    db: Database,
    agent: LinkedInAgent,
    on_config_updated=None,
    next_run_provider: Optional[Callable[[], Optional[datetime]]] = None,
) -> APIRouter:
    router = APIRouter(prefix="/api", dependencies=[Depends(verify_api_key)])

    # --- Jobs ---

    @router.get("/jobs", response_model=List[JobListing])
    def list_jobs(
        visa_status: Optional[str] = Query(
            default=None, description="Comma-separated VisaStatus values, e.g. GREEN,AMBER"
        ),
        user_state: Optional[UserJobState] = None,
        search: Optional[str] = None,
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ):
        statuses: Optional[List[VisaStatus]] = None
        if visa_status:
            try:
                statuses = [VisaStatus(s.strip().upper()) for s in visa_status.split(",") if s.strip()]
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid visa_status: {exc}")
        return db.list_jobs(
            visa_statuses=statuses,
            user_state=user_state,
            search=search,
            limit=limit,
            offset=offset,
        )

    @router.post("/jobs/analyze", response_model=JobListing)
    async def analyze_job(payload: AnalyzeJobRequest):
        """Classify one job on demand from a LinkedIn link or job id."""
        job_id = parse_job_id_input(payload.url)
        if not job_id:
            raise HTTPException(
                status_code=422,
                detail="Could not find a LinkedIn job id in that link. "
                "Use a link like https://www.linkedin.com/jobs/view/1234567890/",
            )
        try:
            return await agent.analyze_job(job_id)
        except AgentBusy as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
        except ChallengeDetected as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"LinkedIn needs verification: {exc}. Sign in via noVNC, then resume.",
            )

    @router.get("/jobs/{job_id}", response_model=JobListing)
    def get_job(job_id: str):
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @router.patch("/jobs/{job_id}", response_model=JobListing)
    def update_job(job_id: str, payload: JobUpdateRequest):
        updated = db.update_job_user_fields(
            job_id, user_state=payload.user_state, notes=payload.notes
        )
        if not updated:
            raise HTTPException(status_code=404, detail="Job not found")
        return updated

    # --- System Config ---

    @router.get("/config")
    def get_config():
        cfg = db.get_system_config()
        data = cfg.model_dump()
        has_key = bool(cfg.llm_api_key or settings.llm_api_key)
        data["llm_api_key"] = None
        data["has_llm_api_key"] = has_key
        data["novnc_url"] = settings.novnc_url
        return data

    @router.put("/config", response_model=SystemConfig)
    def update_config(payload: SystemConfig):
        updated = db.update_system_config(payload)
        if on_config_updated:
            on_config_updated(updated)
        safe_copy = updated.model_copy()
        safe_copy.llm_api_key = None
        return safe_copy

    # --- Search Profiles ---

    @router.get("/search-profiles", response_model=List[SearchProfile])
    def list_search_profiles():
        return db.list_search_profiles()

    @router.post("/search-profiles", response_model=SearchProfile, status_code=201)
    def create_search_profile(payload: SearchProfileCreate):
        return db.create_search_profile(payload)

    @router.put("/search-profiles/{profile_id}", response_model=SearchProfile)
    def update_search_profile(profile_id: int, payload: SearchProfileCreate):
        updated = db.update_search_profile(profile_id, payload)
        if not updated:
            raise HTTPException(status_code=404, detail="Search profile not found")
        return updated

    @router.delete("/search-profiles/{profile_id}")
    def delete_search_profile(profile_id: int):
        if not db.delete_search_profile(profile_id):
            raise HTTPException(status_code=404, detail="Search profile not found")
        return {"deleted": True}

    # --- Session & Option B noVNC Control ---

    @router.get("/session/status", response_model=SessionState)
    def get_session_status():
        return db.get_session_state()

    @router.post("/session/open-browser")
    async def open_login_browser(background_tasks: BackgroundTasks):
        background_tasks.add_task(agent.open_browser_for_login)
        return {
            "status": "opening",
            "novnc_url": settings.novnc_url,
            "message": "Open noVNC to log into LinkedIn or solve the human check.",
        }

    @router.post("/session/resume", response_model=SessionState)
    def resume_session():
        return db.update_session_state(
            SessionStatus.ACTIVE,
            "Session resumed by user after verification.",
        )

    # --- Agent Control ---

    @router.get("/agent/status")
    def agent_status():
        next_run = next_run_provider() if next_run_provider else None
        return {
            "is_scanning": agent.is_scanning,
            "activity": agent.activity,
            "next_run_at": next_run.isoformat() if next_run else None,
            "scan_interval_minutes": db.get_system_config().scan_interval_minutes,
            "session": db.get_session_state(),
        }

    @router.post("/agent/run")
    async def trigger_scan(wait: bool = False, background_tasks: BackgroundTasks = None):
        if wait:
            summary = await agent.run_scan()
            return asdict(summary)
        if agent.is_scanning:
            return {"started": False, "message": "Scan already in progress"}
        # Pass the coroutine function itself: Starlette awaits async callables on the
        # event loop after the response is sent (sync callables go to a threadpool,
        # where asyncio.create_task fails with "no running event loop").
        background_tasks.add_task(agent.run_scan)
        return {"started": True, "message": "LinkedIn job scan started in background"}

    return router
