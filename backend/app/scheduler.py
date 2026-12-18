import logging
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from app.agent.linkedin_agent import LinkedInAgent
from app.db.database import Database

logger = logging.getLogger(__name__)


class ScanScheduler:
    """Manages periodic LinkedIn job scans on a configurable interval."""

    def __init__(self, db: Database, agent: LinkedInAgent) -> None:
        self.db = db
        self.agent = agent
        self.scheduler = AsyncIOScheduler()
        self._job_id = "linkedin_job_scan"

    def start(self) -> None:
        cfg = self.db.get_system_config()
        self.scheduler.add_job(
            self.agent.run_scan,
            "interval",
            minutes=cfg.scan_interval_minutes,
            id=self._job_id,
            replace_existing=True,
        )
        self.scheduler.start()
        logger.info("ScanScheduler started (interval=%dm)", cfg.scan_interval_minutes)

    def reschedule(self, interval_minutes: int) -> None:
        if self.scheduler.running:
            self.scheduler.reschedule_job(
                self._job_id, trigger="interval", minutes=interval_minutes
            )
            logger.info("ScanScheduler rescheduled to %dm", interval_minutes)

    def next_run_time(self):
        """When the next scheduled scan fires (timezone-aware datetime), or None."""
        if not self.scheduler.running:
            return None
        job = self.scheduler.get_job(self._job_id)
        return job.next_run_time if job else None

    def shutdown(self) -> None:
        if self.scheduler.running:
            self.scheduler.shutdown(wait=False)
