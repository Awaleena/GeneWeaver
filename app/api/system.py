"""Backend discovery (/backends) and benchmark history (/benchmarks) endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.core.dependencies import AppContainer, get_container
from app.engine.registry import list_backends
from app.schemas import (
    BackendInfoResponse,
    BackendListResponse,
    BenchmarkListResponse,
    BenchmarkRunResponse,
)

router = APIRouter(tags=["system"])


@router.get("/backends", response_model=BackendListResponse)
def get_backends() -> BackendListResponse:
    """List search backends and honest local GPU availability."""
    items = [
        BackendInfoResponse(
            id=info.id,
            label=info.label,
            available=info.available,
            verified_on_host=info.verified_on_host,
            gpu_name=info.gpu_name,
            message=info.message,
        )
        for info in list_backends()
    ]
    return BackendListResponse(items=items)


@router.get("/benchmarks", response_model=BenchmarkListResponse)
def get_benchmarks(
    limit: int = Query(default=100, ge=1, le=500),
    container: AppContainer = Depends(get_container),
) -> BenchmarkListResponse:
    """Return stored benchmark runs ordered newest first."""
    runs = container.repo.list_benchmark_runs(limit=limit)
    items = [
        BenchmarkRunResponse(
            run_id=r.run_id,
            scenario=r.scenario,
            backend=r.backend,
            genome_size_bp=r.genome_size_bp,
            num_guides=r.num_guides,
            max_mismatches=r.max_mismatches,
            pam=r.pam,
            repeats=r.repeats,
            median_total_seconds=r.median_total_seconds,
            spread_total_seconds=r.spread_total_seconds,
            median_transfer_seconds=r.median_transfer_seconds,
            median_kernel_seconds=r.median_kernel_seconds,
            median_decode_seconds=r.median_decode_seconds,
            median_throughput_mbps=r.median_throughput_mbps,
            site_comparisons_per_sec=r.site_comparisons_per_sec,
            warmup_seconds=r.warmup_seconds,
            hits_found=r.hits_found,
            matches_reference=r.matches_reference,
            notes=r.notes,
            created_at=r.created_at,
        )
        for r in runs
    ]
    return BenchmarkListResponse(items=items, total=len(items))
