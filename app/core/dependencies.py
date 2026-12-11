"""Application dependency container managing DB, catalog, and background job runner."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from fastapi import Request
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import settings
from app.database import DatabaseRepository, create_db_engine, create_session_factory, init_db
from app.services import JobManager, WorkspaceCatalog


@dataclass
class AppContainer:
    """Shared runtime services owned by the FastAPI application lifespan."""

    engine: Engine
    session_factory: sessionmaker[Session]
    repo: DatabaseRepository
    catalog: WorkspaceCatalog
    job_manager: JobManager

    @classmethod
    def create(
        cls,
        *,
        database_url: str | None = None,
        data_dir: Path | None = None,
        num_workers: int = 2,
    ) -> AppContainer:
        resolved_data_dir = data_dir or settings.data_dir
        resolved_data_dir.mkdir(parents=True, exist_ok=True)
        engine = create_db_engine(database_url or settings.database_url)
        init_db(engine)
        session_factory = create_session_factory(engine)
        repo = DatabaseRepository(session_factory)
        catalog = WorkspaceCatalog(data_dir=resolved_data_dir, persist_files=True, repo=repo)
        catalog.hydrate_from_repo()
        job_manager = JobManager(catalog, num_workers=num_workers, repo=repo)
        job_manager.hydrate_from_repo()
        return cls(
            engine=engine,
            session_factory=session_factory,
            repo=repo,
            catalog=catalog,
            job_manager=job_manager,
        )

    def close(self) -> None:
        self.job_manager.shutdown(wait=True)
        self.engine.dispose()


def get_container(request: Request) -> AppContainer:
    """FastAPI dependency returning the active AppContainer."""
    return request.app.state.container
