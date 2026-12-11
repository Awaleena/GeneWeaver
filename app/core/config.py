"""Application settings loaded from environment variables with safe defaults."""

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Central configuration for GeneWeaver."""

    app_name: str = "GeneWeaver: CRISPR Alignment Engine"
    app_version: str = "0.1.0"
    environment: str = os.getenv("GENEWEAVER_ENV", "development")
    host: str = os.getenv("GENEWEAVER_HOST", "127.0.0.1")
    port: int = int(os.getenv("GENEWEAVER_PORT", "8000"))
    log_level: str = os.getenv("GENEWEAVER_LOG_LEVEL", "INFO")
    base_dir: Path = Path(__file__).resolve().parents[2]
    data_dir: Path = base_dir / "data"
    database_url: str = os.getenv(
        "GENEWEAVER_DATABASE_URL",
        f"sqlite:///{(Path(__file__).resolve().parents[2] / 'geneweaver.db').as_posix()}",
    )
    max_upload_bytes: int = int(os.getenv("GENEWEAVER_MAX_UPLOAD_BYTES", str(50 * 1024 * 1024)))
    max_synthetic_length: int = int(os.getenv("GENEWEAVER_MAX_SYNTHETIC_LENGTH", str(200_000_000)))
    guide_length: int = 20
    default_pam: str = "NGG"
    min_pam_length: int = 2
    max_pam_length: int = 8
    max_mismatches_limit: int = 4


settings = Settings()
