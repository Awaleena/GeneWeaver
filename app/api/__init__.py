"""API router exports."""

from app.api.genomes import router as genomes_router
from app.api.guides import router as guides_router
from app.api.health import router as health_router
from app.api.jobs import router as jobs_router
from app.api.system import router as system_router

__all__ = [
    "genomes_router",
    "guides_router",
    "health_router",
    "jobs_router",
    "system_router",
]
