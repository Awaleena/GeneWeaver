"""Uvicorn entry point for GeneWeaver."""

import uvicorn

from app.core.config import settings
from app.main import app

__all__ = ["app"]

if __name__ == "__main__":
    uvicorn.run("main:app", host=settings.host, port=settings.port, reload=False)
