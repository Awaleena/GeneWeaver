"""SQLAlchemy ORM models for GeneWeaver persistent metadata, jobs, hits, and benchmarks.

Note: Raw genome DNA sequences are stored in FASTA files on disk (`file_path`) and
packed 2-bit arrays in memory — never stored as raw sequence blobs in SQLite.
"""

from __future__ import annotations

from datetime import datetime
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.database.session import Base


class GenomeORM(Base):
    """Persisted genome metadata and FASTA file path."""

    __tablename__ = "genomes"

    genome_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    total_length: Mapped[int] = mapped_column(Integer, nullable=False)
    n_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    chromosomes_json: Mapped[str] = mapped_column(Text, nullable=False)
    file_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False, default="fasta")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class GuideORM(Base):
    """Persisted validated 20-nt CRISPR guide sequence."""

    __tablename__ = "guides"

    guide_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    sequence: Mapped[str] = mapped_column(String(32), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class SearchJobORM(Base):
    """Persisted search job state, parameters, and timing breakdown."""

    __tablename__ = "search_jobs"

    job_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    genome_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("genomes.genome_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    guide_ids_json: Mapped[str] = mapped_column(Text, nullable=False)
    pam: Mapped[str] = mapped_column(String(16), nullable=False)
    max_mismatches: Mapped[int] = mapped_column(Integer, nullable=False)
    backend: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    total_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    transfer_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    kernel_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    decode_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    throughput_mbps: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    total_hits: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    skipped_n_sites: Mapped[int] = mapped_column(Integer, nullable=False, default=0)


class HitORM(Base):
    """Bulk-inserted alignment hit row linked to a SearchJob."""

    __tablename__ = "hits"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("search_jobs.job_id", ondelete="CASCADE"),
        nullable=False,
    )
    guide_id: Mapped[str] = mapped_column(String(64), nullable=False)
    chromosome: Mapped[str] = mapped_column(String(128), nullable=False)
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    strand: Mapped[str] = mapped_column(String(1), nullable=False)
    mismatches: Mapped[int] = mapped_column(Integer, nullable=False)
    mismatch_positions_json: Mapped[str] = mapped_column(Text, nullable=False)
    site_sequence: Mapped[str] = mapped_column(String(32), nullable=False)
    pam_sequence: Mapped[str] = mapped_column(String(16), nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    seed_mismatches: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    __table_args__ = (
        Index("ix_hits_job_filter", "job_id", "mismatches", "strand", "chromosome"),
        Index("ix_hits_job_guide", "job_id", "guide_id"),
    )


class BenchmarkRunORM(Base):
    """Persisted benchmark measurement record."""

    __tablename__ = "benchmark_runs"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    scenario: Mapped[str] = mapped_column(String(128), nullable=False)
    backend: Mapped[str] = mapped_column(String(32), nullable=False)
    genome_size_bp: Mapped[int] = mapped_column(Integer, nullable=False)
    num_guides: Mapped[int] = mapped_column(Integer, nullable=False)
    max_mismatches: Mapped[int] = mapped_column(Integer, nullable=False)
    pam: Mapped[str] = mapped_column(String(16), nullable=False, default="NGG")
    repeats: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    median_total_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    spread_total_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    median_transfer_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    median_kernel_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    median_decode_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    median_throughput_mbps: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    site_comparisons_per_sec: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    warmup_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    hits_found: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    matches_reference: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
