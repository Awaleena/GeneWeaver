"""Genome management endpoints (/genomes)."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile, status

from app.core.config import settings
from app.core.dependencies import AppContainer, get_container
from app.core.exceptions import PayloadTooLargeError, ValidationError
from app.models.domain import Genome
from app.schemas import (
    ChromosomeResponse,
    DeleteResponse,
    GenomeListResponse,
    GenomeResponse,
    SyntheticGenomeRequest,
)
from app.utils.validation import sanitize_filename

router = APIRouter(prefix="/genomes", tags=["genomes"])


def _to_genome_response(genome: Genome) -> GenomeResponse:
    return GenomeResponse(
        genome_id=genome.genome_id,
        name=genome.name,
        total_length=genome.total_length,
        n_count=genome.n_count,
        source_type=genome.source_type,
        sequences=[
            ChromosomeResponse(
                name=c.name,
                length=c.length,
                offset=c.offset,
                n_count=c.n_count,
            )
            for c in genome.sequences
        ],
        created_at=genome.created_at,
    )


async def _read_upload_bounded(upload: UploadFile) -> bytes:
    """Read UploadFile up to max_upload_bytes + 1 to reject oversized payloads safely."""
    limit = settings.max_upload_bytes
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(65536)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise PayloadTooLargeError(
                f"FASTA upload exceeds maximum allowed size ({limit} bytes)."
            )
        chunks.append(chunk)
    return b"".join(chunks)


@router.post(
    "",
    response_model=GenomeResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a FASTA file (multipart/form-data) or generate a synthetic genome (application/json)",
)
async def create_genome(
    request: Request,
    container: AppContainer = Depends(get_container),
) -> GenomeResponse:
    """Register a genome from either multipart FASTA upload or JSON synthetic parameters."""
    content_type = request.headers.get("content-type", "").lower()

    if "multipart/form-data" in content_type:
        form = await request.form()
        uploaded = form.get("file")
        if uploaded is None or not hasattr(uploaded, "read"):
            raise ValidationError("Multipart request must include a 'file' FASTA upload.")
        raw_bytes = await _read_upload_bounded(uploaded)  # type: ignore[arg-type]
        raw_filename = getattr(uploaded, "filename", None) or "upload.fasta"
        safe_name = sanitize_filename(raw_filename, fallback="upload.fasta")
        provided_name = form.get("name")
        genome_name = str(provided_name).strip() if provided_name else Path(safe_name).stem or "uploaded-genome"
        genome = container.catalog.register_fasta_bytes(
            name=genome_name,
            raw_bytes=raw_bytes,
            filename=safe_name,
        )
        return _to_genome_response(genome)

    if "application/json" in content_type or not content_type:
        try:
            body = await request.json()
        except Exception as exc:
            raise ValidationError(f"Malformed JSON request body: {exc}") from exc
        payload = SyntheticGenomeRequest.model_validate(body)
        genome = container.catalog.generate_and_register_synthetic(
            name=payload.name,
            total_length=payload.total_length,
            num_chromosomes=payload.num_chromosomes,
            seed=payload.seed,
            n_fraction=payload.n_fraction,
            gc_content=payload.gc_content,
        )
        return _to_genome_response(genome)

    raise ValidationError(
        "Unsupported Content-Type for POST /genomes. Use multipart/form-data (FASTA) or application/json (synthetic)."
    )


@router.post(
    "/upload",
    response_model=GenomeResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a FASTA file (typed Swagger helper)",
)
async def upload_genome_fasta(
    file: UploadFile = File(...),
    name: str | None = Form(default=None),
    container: AppContainer = Depends(get_container),
) -> GenomeResponse:
    """Upload and parse a FASTA file."""
    raw_bytes = await _read_upload_bounded(file)
    safe_name = sanitize_filename(file.filename or "upload.fasta", fallback="upload.fasta")
    genome_name = name.strip() if name and name.strip() else (Path(safe_name).stem or "uploaded-genome")
    genome = container.catalog.register_fasta_bytes(
        name=genome_name,
        raw_bytes=raw_bytes,
        filename=safe_name,
    )
    return _to_genome_response(genome)


@router.post(
    "/synthetic",
    response_model=GenomeResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Generate a deterministic synthetic genome (typed Swagger helper)",
)
def generate_synthetic(
    payload: SyntheticGenomeRequest,
    container: AppContainer = Depends(get_container),
) -> GenomeResponse:
    """Generate and register a deterministic synthetic genome."""
    genome = container.catalog.generate_and_register_synthetic(
        name=payload.name,
        total_length=payload.total_length,
        num_chromosomes=payload.num_chromosomes,
        seed=payload.seed,
        n_fraction=payload.n_fraction,
        gc_content=payload.gc_content,
    )
    return _to_genome_response(genome)


@router.post(
    "/demo",
    response_model=GenomeResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Load the built-in hand-built educational demo genome and sample guides",
)
def load_demo_genome(container: AppContainer = Depends(get_container)) -> GenomeResponse:
    """Load backend/data/demo_genome.fasta and register demo guides if not already present."""
    demo_fasta = settings.base_dir / "data" / "demo_genome.fasta"
    genome = container.catalog.register_fasta_file(
        name="demo_genome",
        path=demo_fasta,
        source_type="demo",
    )

    demo_guides_path = settings.base_dir / "data" / "demo_guides.json"
    if demo_guides_path.exists():
        meta = json.loads(demo_guides_path.read_text(encoding="utf-8"))
        existing = {(g.name, g.sequence) for g in container.catalog.list_guides()}
        for g in meta.get("guides", []):
            key = (g["name"], g["sequence"])
            if key not in existing:
                container.catalog.register_guide(name=g["name"], sequence=g["sequence"])

    return _to_genome_response(genome)


@router.get("", response_model=GenomeListResponse)
def list_genomes(container: AppContainer = Depends(get_container)) -> GenomeListResponse:
    """List all registered genomes."""
    genomes = [_to_genome_response(g) for g in container.catalog.list_genomes()]
    return GenomeListResponse(items=genomes, total=len(genomes))


@router.get("/{genome_id}", response_model=GenomeResponse)
def get_genome(genome_id: str, container: AppContainer = Depends(get_container)) -> GenomeResponse:
    """Fetch metadata for a single genome."""
    return _to_genome_response(container.catalog.get_genome(genome_id))


@router.delete("/{genome_id}", response_model=DeleteResponse)
def delete_genome(genome_id: str, container: AppContainer = Depends(get_container)) -> DeleteResponse:
    """Delete a genome and cascade-remove associated jobs and hits."""
    container.catalog.delete_genome(genome_id)
    container.job_manager.purge_jobs_for_genome(genome_id)
    return DeleteResponse(deleted=True, id=genome_id)
