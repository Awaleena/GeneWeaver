"""Search job lifecycle and paginated hit retrieval endpoints (/jobs)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, status

from app.core.config import settings
from app.core.dependencies import AppContainer, get_container
from app.engine.scoring import summarize_hits
from app.models.domain import Hit, SearchJob
from app.schemas import (
    HitPageResponse,
    HitResponse,
    JobSummaryResponse,
    JobTimingsResponse,
    SearchJobCreateRequest,
    SearchJobListResponse,
    SearchJobResponse,
)

router = APIRouter(prefix="/jobs", tags=["jobs"])


def _to_job_response(job: SearchJob) -> SearchJobResponse:
    return SearchJobResponse(
        job_id=job.job_id,
        genome_id=job.genome_id,
        guide_ids=list(job.guide_ids),
        pam=job.pam,
        max_mismatches=job.max_mismatches,
        backend=job.backend,
        status=job.status,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
        timings=JobTimingsResponse(
            total_seconds=job.timings.total_seconds,
            transfer_seconds=job.timings.transfer_seconds,
            kernel_seconds=job.timings.kernel_seconds,
            decode_seconds=job.timings.decode_seconds,
            throughput_mbps=job.timings.throughput_mbps,
        ),
        error_message=job.error_message,
        total_hits=job.total_hits,
        skipped_n_sites=job.skipped_n_sites,
    )


def _to_hit_response(hit: Hit) -> HitResponse:
    return HitResponse(
        job_id=hit.job_id,
        guide_id=hit.guide_id,
        chromosome=hit.chromosome,
        position=hit.position,
        strand=hit.strand,
        mismatches=hit.mismatches,
        mismatch_positions=list(hit.mismatch_positions),
        site_sequence=hit.site_sequence,
        pam_sequence=hit.pam_sequence,
        score=hit.score,
        seed_mismatches=hit.seed_mismatches,
    )


@router.post("", response_model=SearchJobResponse, status_code=status.HTTP_202_ACCEPTED)
def submit_job(
    payload: SearchJobCreateRequest,
    container: AppContainer = Depends(get_container),
) -> SearchJobResponse:
    """Enqueue an asynchronous CRISPR alignment search job."""
    job = container.job_manager.submit_job(
        genome_id=payload.genome_id,
        guide_ids=payload.guide_ids,
        pam=payload.pam,
        max_mismatches=payload.max_mismatches,
        backend=payload.backend,
    )
    return _to_job_response(job)


@router.get("", response_model=SearchJobListResponse)
def list_jobs(container: AppContainer = Depends(get_container)) -> SearchJobListResponse:
    """List submitted search jobs ordered newest first."""
    items = [_to_job_response(j) for j in container.job_manager.list_jobs()]
    return SearchJobListResponse(items=items, total=len(items))


@router.get("/{job_id}", response_model=SearchJobResponse)
def get_job(job_id: str, container: AppContainer = Depends(get_container)) -> SearchJobResponse:
    """Poll status, timings, and summary counts for a search job."""
    return _to_job_response(container.job_manager.get_job(job_id))


@router.delete("/{job_id}", response_model=SearchJobResponse)
def cancel_job(job_id: str, container: AppContainer = Depends(get_container)) -> SearchJobResponse:
    """Cancel a PENDING or RUNNING search job."""
    return _to_job_response(container.job_manager.cancel_job(job_id))


@router.get("/{job_id}/hits", response_model=HitPageResponse)
def get_job_hits(
    job_id: str,
    limit: int = Query(default=50, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    mismatches: int | None = Query(default=None, ge=0, le=settings.max_mismatches_limit),
    strand: str | None = Query(default=None),
    chromosome: str | None = Query(default=None),
    guide_id: str | None = Query(default=None),
    container: AppContainer = Depends(get_container),
) -> HitPageResponse:
    """Fetch paginated, filterable alignment hits for a search job."""
    hits, total = container.job_manager.get_job_hits(
        job_id,
        limit=limit,
        offset=offset,
        mismatches=mismatches,
        strand=strand,
        chromosome=chromosome,
        guide_id=guide_id,
    )
    return HitPageResponse(
        job_id=job_id,
        items=[_to_hit_response(h) for h in hits],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{job_id}/summary", response_model=JobSummaryResponse)
def get_job_summary(
    job_id: str,
    container: AppContainer = Depends(get_container),
) -> JobSummaryResponse:
    """Return off-target mismatch-count histogram and scoring summary for a job."""
    job = container.job_manager.get_job(job_id)
    # Collect all hits for histogram summary in pages of 1000.
    collected: list[Hit] = []
    offset = 0
    while True:
        page, total = container.job_manager.get_job_hits(job_id, limit=1000, offset=offset)
        collected.extend(page)
        offset += len(page)
        if not page or offset >= total:
            break
    summary = summarize_hits(collected, max_mismatches=job.max_mismatches)
    return JobSummaryResponse(
        job_id=job_id,
        total_hits=summary.total_hits,
        mismatch_histogram=summary.mismatch_histogram,
        seed_mismatch_hits=summary.seed_mismatch_hits,
        exact_matches=summary.exact_matches,
        scoring_model=summary.scoring_model,
        disclaimer=summary.disclaimer,
    )
