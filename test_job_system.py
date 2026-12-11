"""Tests for background JobManager, cancellation, pagination, and concurrency (Phase 8)."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time

import pytest

from app.core.exceptions import (
    BackendUnavailableError,
    JobStateError,
    ResourceNotFoundError,
)
from app.engine.gpu import probe_gpu_backend
from app.engine.registry import run_search
from app.models.domain import BackendType, JobStatus
from app.services.catalog import WorkspaceCatalog
from app.services.job_manager import JobManager

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _build_demo_catalog(tmp_path: Path) -> tuple[WorkspaceCatalog, str, list[str]]:
    catalog = WorkspaceCatalog(data_dir=tmp_path, persist_files=True)
    genome = catalog.register_fasta_file(
        name="demo",
        path=DATA_DIR / "demo_genome.fasta",
        source_type="demo",
    )
    demo_meta = json.loads((DATA_DIR / "demo_guides.json").read_text(encoding="utf-8"))
    guide_ids = [
        catalog.register_guide(name=g["name"], sequence=g["sequence"]).guide_id
        for g in demo_meta["guides"]
    ]
    return catalog, genome.genome_id, guide_ids


def test_job_lifecycle_complete_pagination_and_filters(tmp_path: Path) -> None:
    catalog, genome_id, guide_ids = _build_demo_catalog(tmp_path)
    manager = JobManager(catalog, num_workers=1)
    try:
        job = manager.submit_job(
            genome_id=genome_id,
            guide_ids=guide_ids,
            pam="NGG",
            max_mismatches=4,
            backend=BackendType.CPU_NUMPY,
        )
        assert job.status in {JobStatus.PENDING, JobStatus.RUNNING, JobStatus.COMPLETED}

        done = manager.wait_for_job(job.job_id, timeout=5.0)
        assert done.status == JobStatus.COMPLETED
        assert done.started_at is not None
        assert done.finished_at is not None
        assert done.total_hits >= 7
        assert done.skipped_n_sites == 1

        # Pagination
        page1, total = manager.get_job_hits(job.job_id, limit=3, offset=0)
        page2, _ = manager.get_job_hits(job.job_id, limit=3, offset=3)
        assert total == done.total_hits
        assert len(page1) == 3
        assert len(page2) == 3

        # Filters (mismatches, strand, chromosome, guide_id)
        exact_hits, exact_total = manager.get_job_hits(job.job_id, mismatches=0)
        assert exact_total == 3
        assert all(h.mismatches == 0 for h in exact_hits)

        minus_hits, _ = manager.get_job_hits(job.job_id, strand="-", chromosome="chrDemo1")
        assert all(h.strand == "-" and h.chromosome == "chrDemo1" for h in minus_hits)

        alpha_hits, _ = manager.get_job_hits(job.job_id, guide_id=guide_ids[0])
        assert len(alpha_hits) == 5

        # Cannot cancel an already completed job
        with pytest.raises(JobStateError):
            manager.cancel_job(job.job_id)
    finally:
        manager.shutdown(wait=True)


def test_job_failure_lifecycle_and_unavailable_backend(tmp_path: Path) -> None:
    catalog, genome_id, guide_ids = _build_demo_catalog(tmp_path)

    if not probe_gpu_backend().available:
        manager = JobManager(catalog, num_workers=1)
        try:
            with pytest.raises(BackendUnavailableError):
                manager.submit_job(
                    genome_id=genome_id,
                    guide_ids=guide_ids,
                    backend=BackendType.GPU_CUDA,
                )
        finally:
            manager.shutdown(wait=True)

    # Simulated runner failure marks job FAILED cleanly without killing worker
    def failing_runner(*args, **kwargs):
        raise RuntimeError("Simulated engine failure")

    manager_fail = JobManager(catalog, num_workers=1, search_runner=failing_runner)
    try:
        job = manager_fail.submit_job(
            genome_id=genome_id,
            guide_ids=guide_ids,
            backend=BackendType.CPU_NUMPY,
        )
        done = manager_fail.wait_for_job(job.job_id, timeout=5.0)
        assert done.status == JobStatus.FAILED
        assert "Simulated engine failure" in (done.error_message or "")
    finally:
        manager_fail.shutdown(wait=True)


def test_job_cancellation_pending_and_running(tmp_path: Path) -> None:
    catalog, genome_id, guide_ids = _build_demo_catalog(tmp_path)
    gate = threading.Event()
    running_started = threading.Event()

    def slow_runner(*args, cancel_event: threading.Event | None = None, **kwargs):
        running_started.set()
        for _ in range(50):
            if cancel_event is not None and cancel_event.is_set():
                from app.core.exceptions import JobCancelledError

                raise JobCancelledError(kwargs.get("job_id", "job"))
            time.sleep(0.02)
        return run_search(*args, **kwargs)

    # 1 worker so second job stays PENDING while first is RUNNING
    manager = JobManager(catalog, num_workers=1, search_runner=slow_runner)
    try:
        j1 = manager.submit_job(
            genome_id=genome_id, guide_ids=guide_ids, backend=BackendType.CPU_NUMPY
        )
        assert running_started.wait(timeout=2.0)

        j2 = manager.submit_job(
            genome_id=genome_id, guide_ids=guide_ids, backend=BackendType.CPU_NUMPY
        )
        # Cancel j2 while still PENDING
        cancelled_j2 = manager.cancel_job(j2.job_id)
        assert cancelled_j2.status == JobStatus.CANCELLED

        # Cancel j1 while RUNNING
        manager.cancel_job(j1.job_id)
        done_j1 = manager.wait_for_job(j1.job_id, timeout=5.0)
        assert done_j1.status == JobStatus.CANCELLED
    finally:
        gate.set()
        manager.shutdown(wait=True)


def test_concurrent_job_submissions_thread_safe(tmp_path: Path) -> None:
    catalog, genome_id, guide_ids = _build_demo_catalog(tmp_path)
    manager = JobManager(catalog, num_workers=2)
    try:
        def submit_one(idx: int) -> str:
            backend = BackendType.CPU_NUMPY if idx % 2 == 0 else BackendType.REFERENCE
            job = manager.submit_job(
                genome_id=genome_id,
                guide_ids=guide_ids,
                pam="NGG",
                max_mismatches=4,
                backend=backend,
            )
            return job.job_id

        with ThreadPoolExecutor(max_workers=6) as pool:
            job_ids = list(pool.map(submit_one, range(12)))

        assert len(set(job_ids)) == 12
        results = [manager.wait_for_job(jid, timeout=10.0) for jid in job_ids]
        assert all(r.status == JobStatus.COMPLETED for r in results)
        assert len({r.total_hits for r in results}) == 1
        assert len(manager.list_jobs()) == 12
    finally:
        manager.shutdown(wait=True)


def test_unknown_ids_raise_not_found(tmp_path: Path) -> None:
    catalog, _, guide_ids = _build_demo_catalog(tmp_path)
    manager = JobManager(catalog, num_workers=1)
    try:
        with pytest.raises(ResourceNotFoundError):
            manager.submit_job(genome_id="missing", guide_ids=guide_ids)
        with pytest.raises(ResourceNotFoundError):
            manager.get_job("missing")
        with pytest.raises(ResourceNotFoundError):
            manager.cancel_job("missing")
        with pytest.raises(ResourceNotFoundError):
            manager.get_job_hits("missing")
    finally:
        manager.shutdown(wait=True)
