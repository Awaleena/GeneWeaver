"""Guide RNA management endpoints (/guides)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status

from app.core.dependencies import AppContainer, get_container
from app.models.domain import Guide
from app.schemas import (
    GuideBatchCreateRequest,
    GuideCreateRequest,
    GuideListResponse,
    GuideResponse,
)

router = APIRouter(prefix="/guides", tags=["guides"])


def _to_guide_response(guide: Guide) -> GuideResponse:
    return GuideResponse(
        guide_id=guide.guide_id,
        name=guide.name,
        sequence=guide.sequence,
        created_at=guide.created_at,
    )


@router.post("", response_model=GuideResponse, status_code=status.HTTP_201_CREATED)
def create_guide(
    payload: GuideCreateRequest,
    container: AppContainer = Depends(get_container),
) -> GuideResponse:
    """Validate and register a 20-nt CRISPR guide sequence (A/C/G/T only)."""
    guide = container.catalog.register_guide(name=payload.name, sequence=payload.sequence)
    return _to_guide_response(guide)


@router.post("/batch", response_model=GuideListResponse, status_code=status.HTTP_201_CREATED)
def create_guides_batch(
    payload: GuideBatchCreateRequest,
    container: AppContainer = Depends(get_container),
) -> GuideListResponse:
    """Validate and register a batch of 20-nt guides."""
    guides = container.catalog.register_guides_batch([(g.name, g.sequence) for g in payload.guides])
    items = [_to_guide_response(g) for g in guides]
    return GuideListResponse(items=items, total=len(items))


@router.get("", response_model=GuideListResponse)
def list_guides(container: AppContainer = Depends(get_container)) -> GuideListResponse:
    """List all registered guides."""
    items = [_to_guide_response(g) for g in container.catalog.list_guides()]
    return GuideListResponse(items=items, total=len(items))


@router.get("/{guide_id}", response_model=GuideResponse)
def get_guide(guide_id: str, container: AppContainer = Depends(get_container)) -> GuideResponse:
    """Fetch a registered guide by ID."""
    return _to_guide_response(container.catalog.get_guide(guide_id))
