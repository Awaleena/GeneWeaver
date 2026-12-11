"""Tests for Pydantic schemas and domain models (Phase 2)."""

import pytest
from pydantic import ValidationError as PydanticValidationError

from app.models import BackendType, JobStatus
from app.schemas import GuideCreateRequest, SearchJobCreateRequest, SyntheticGenomeRequest


def test_guide_schema_normalizes_and_validates() -> None:
    req = GuideCreateRequest(name="  guide1 ", sequence="acgtacgtacgtacgtacgt")
    assert req.name == "guide1"
    assert req.sequence == "ACGTACGTACGTACGTACGT"

    with pytest.raises(PydanticValidationError):
        GuideCreateRequest(name="bad", sequence="ACGT")

    with pytest.raises(PydanticValidationError):
        GuideCreateRequest(name="bad", sequence="ACGTACGTACGTACGTACGN")


def test_search_job_schema_validates_pam_and_mismatches() -> None:
    req = SearchJobCreateRequest(
        genome_id="g1",
        guide_ids=["guide1"],
        pam="ngg",
        max_mismatches=4,
        backend=BackendType.REFERENCE,
    )
    assert req.pam == "NGG"
    assert req.max_mismatches == 4
    assert JobStatus.PENDING.value == "PENDING"

    with pytest.raises(PydanticValidationError):
        SearchJobCreateRequest(genome_id="g1", guide_ids=["guide1"], pam="INVALID")

    with pytest.raises(PydanticValidationError):
        SearchJobCreateRequest(genome_id="g1", guide_ids=["guide1"], max_mismatches=5)


def test_synthetic_genome_schema_validates_bounds() -> None:
    req = SyntheticGenomeRequest(name="test-genome", total_length=1000, num_chromosomes=2)
    assert req.name == "test-genome"
    with pytest.raises(PydanticValidationError):
        SyntheticGenomeRequest(name="   ", total_length=1000)
