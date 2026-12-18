from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.agent.linkedin_agent import LinkedInAgent
from app.api.routes import create_router
from app.db.database import Database
from app.scheduler import ScanScheduler

WEB_INDEX = Path(__file__).parent / "web" / "index.html"


def create_app(db_path: Path = None, enable_scheduler: bool = True) -> FastAPI:
    db = Database(db_path=db_path)
    agent = LinkedInAgent(db=db)
    scheduler = ScanScheduler(db=db, agent=agent) if enable_scheduler else None

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if scheduler:
            scheduler.start()
        yield
        if scheduler:
            scheduler.shutdown()
        db.close()

    app = FastAPI(
        title="LinkedIn H1B Job Alert & Classifier",
        version="0.1.0",
        lifespan=lifespan,
    )

    def on_config_updated(cfg):
        if scheduler:
            scheduler.reschedule(cfg.scan_interval_minutes)

    app.include_router(
        create_router(
            db=db,
            agent=agent,
            on_config_updated=on_config_updated,
            next_run_provider=scheduler.next_run_time if scheduler else None,
        )
    )

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/", include_in_schema=False)
    def dashboard():
        return FileResponse(WEB_INDEX)

    return app


app = create_app()
