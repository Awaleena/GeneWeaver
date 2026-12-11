"""Tests for SQLAlchemy/SQLite persistence, bulk hit insert, and hydration (Phase 9)."""

import json
from pathlib import Path

from sqlalchemy import inspect, select

from app.database import (
    BenchmarkRunRecord,
    DatabaseRepository,
    GenomeORM,
    create_db_engine,
    create_session_factory,
    init_db,
)
from app.models.domain import BackendType, Hit, JobStatus
from app.services.catalog import WorkspaceCatalog
from app.services.job_manager import JobManager

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _make_repo(tmp_path: Path) -> DatabaseRepository:
    db_path = tmp_path / "test_geneweaver.db"
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    init_db(engine)
    return DatabaseRepository(create_session_factory(engine))


def test_schema_excludes_raw_sequence_columns_and_persists_metadata(tmp_path: Path) -> None:
    db_path = tmp_path / "schema.db"
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    init_db(engine)
    inspector = inspect(engine)

    tables = set(inspector.get_table_names())
    assert {"genomes", "guides", "search_jobs", "hits", "benchmark_runs"} <= tables

    genome_cols = {col["name"] for col in inspector.get_columns("genomes")}
    assert "sequence" not in genome_cols
    assert "raw_sequence" not in genome_cols
    assert {"genome_id", "name", "total_length", "n_count", "file_path"} <= genome_cols


def test_bulk_insert_5000_hits_and_filtered_queries(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    catalog = WorkspaceCatalog(data_dir=tmp_path, repo=repo)
    genome = catalog.register_fasta_file(name="demo", path=DATA_DIR / "demo_genome.fasta")
    guide = catalog.register_guide(name="g1", sequence="GCTGAATCGTACGTTAGCTA")

    manager = JobManager(catalog, num_workers=1, repo=repo)
    try:
        job = manager.submit_job(
            genome_id=genome.genome_id,
            guide_ids=[guide.guide_id],
            pam="NGG",
            max_mismatches=4,
            backend=BackendType.CPU_NUMPY,
        )
        done = manager.wait_for_job(job.job_id, timeout=5.0)
        assert done.status == JobStatus.COMPLETED
    finally:
        manager.shutdown(wait=True)

    # Now bulk-insert 5,500 synthetic Hit rows across multiple chunk_size batches.
    synthetic_hits = [
        Hit(
            job_id=done.job_id,
            guide_id=guide.guide_id,
            chromosome="chrDemo1" if idx % 2 == 0 else "chrDemo2",
            position=idx * 10,
            strand="+" if idx % 3 != 0 else "-",
            mismatches=idx % 5,
            mismatch_positions=list(range(idx % 5)),
            site_sequence="GCTGAATCGTACGTTAGCTA",
            pam_sequence="AGG",
            score=0.5,
            seed_mismatches=0,
        )
        for idx in range(5500)
    ]
    inserted = repo.bulk_insert_hits(done.job_id, synthetic_hits, chunk_size=1000)
    assert inserted == 5500

    page, total = repo.query_job_hits(done.job_id, limit=25, offset=50, mismatches=0, strand="+")
    assert len(page) == 25
    assert total > 0
    assert all(h.mismatches == 0 and h.strand == "+" for h in page)


def test_end_to_end_persistence_hydration_and_cascade_delete(tmp_path: Path) -> None:
    db_path = tmp_path / "persist.db"
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    init_db(engine)
    session_factory = create_session_factory(engine)
    repo = DatabaseRepository(session_factory)

    # 1. Populate catalog & run a job
    catalog1 = WorkspaceCatalog(data_dir=tmp_path, persist_files=True, repo=repo)
    genome = catalog1.generate_and_register_synthetic(
        name="syn-db",
        total_length=5000,
        num_chromosomes=2,
        seed=42,
    )
    demo_meta = json.loads((DATA_DIR / "demo_guides.json").read_text(encoding="utf-8"))
    g1 = catalog1.register_guide(
        name=demo_meta["guides"][0]["name"],
        sequence=demo_meta["guides"][0]["sequence"],
    )

    manager1 = JobManager(catalog1, num_workers=1, repo=repo)
    try:
        job = manager1.submit_job(
            genome_id=genome.genome_id,
            guide_ids=[g1.guide_id],
            pam="NGG",
            max_mismatches=4,
            backend=BackendType.CPU_NUMPY,
        )
        done = manager1.wait_for_job(job.job_id, timeout=5.0)
        assert done.status == JobStatus.COMPLETED
    finally:
        manager1.shutdown(wait=True)

    # Confirm raw sequence is not stored in GenomeORM
    with session_factory() as session:
        row = session.scalar(select(GenomeORM).where(GenomeORM.genome_id == genome.genome_id))
        assert row is not None
        assert row.file_path is not None
        assert "ACGT" not in row.chromosomes_json

    # 2. Simulate fresh server restart: hydrate new catalog + JobManager from same SQLite DB
    catalog2 = WorkspaceCatalog(data_dir=tmp_path, persist_files=True, repo=repo)
    catalog2.hydrate_from_repo()
    manager2 = JobManager(catalog2, num_workers=1, repo=repo)
    try:
        manager2.hydrate_from_repo()
        reloaded_genome = catalog2.get_genome(genome.genome_id)
        assert reloaded_genome.name == "syn-db"
        # Lazy FASTA reload + encoding on restart works cleanly
        enc = catalog2.get_encoded_genome(genome.genome_id)
        assert enc.total_length == 5000

        reloaded_job = manager2.get_job(done.job_id)
        assert reloaded_job.status == JobStatus.COMPLETED
        hits_page, total_hits = manager2.get_job_hits(done.job_id, limit=50, offset=0)
        assert total_hits == done.total_hits
        assert len(hits_page) == min(50, done.total_hits)

        # Delete genome cascades jobs and hits in SQLite
        catalog2.delete_genome(genome.genome_id)
        manager2.purge_jobs_for_genome(genome.genome_id)
        assert repo.get_job(done.job_id) is None
    finally:
        manager2.shutdown(wait=True)


def test_benchmark_run_persistence(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    run = BenchmarkRunRecord(
        run_id="bench-1",
        scenario="1Mbp_10g_k4",
        backend="cpu_numpy",
        genome_size_bp=1_000_000,
        num_guides=10,
        max_mismatches=4,
        pam="NGG",
        repeats=3,
        median_total_seconds=0.123,
        spread_total_seconds=0.01,
        median_transfer_seconds=0.0,
        median_kernel_seconds=0.11,
        median_decode_seconds=0.013,
        median_throughput_mbps=8.13,
        site_comparisons_per_sec=1_000_000.0,
        warmup_seconds=None,
        hits_found=12,
        matches_reference=True,
        notes="test run",
    )
    repo.save_benchmark_run(run)
    runs = repo.list_benchmark_runs()
    assert len(runs) == 1
    assert runs[0].run_id == "bench-1"
    assert runs[0].matches_reference is True
