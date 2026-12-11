"""Tests for domain input validation and filename sanitization (Phase 2)."""

import pytest

from app.core.exceptions import ValidationError
from app.utils.validation import (
    iupac_matches,
    sanitize_filename,
    validate_genome_sequence,
    validate_guide_sequence,
    validate_identifier_name,
    validate_mismatch_limit,
    validate_pam_pattern,
)


def test_validate_guide_sequence_accepts_and_normalizes() -> None:
    assert validate_guide_sequence("  gctgaatcgtacgttagcta ") == "GCTGAATCGTACGTTAGCTA"


@pytest.mark.parametrize(
    "bad_guide",
    [
        "",
        "ACGT",
        "A" * 19,
        "A" * 21,
        "GCTGAATCGTACGTTAGCTN",  # N not allowed in guides
        "GCTGAATCGTACGTTAGCTU",  # RNA U not allowed in DNA-normalized guides
        "GCTGAATCGTACGTTAGCT1",
    ],
)
def test_validate_guide_sequence_rejects_invalid(bad_guide: str) -> None:
    with pytest.raises(ValidationError):
        validate_guide_sequence(bad_guide)


def test_validate_pam_pattern_supports_iupac() -> None:
    assert validate_pam_pattern("ngg") == "NGG"
    assert validate_pam_pattern("tttv") == "TTTV"
    assert validate_pam_pattern("NGRRN") == "NGRRN"
    assert iupac_matches("A", "R")
    assert not iupac_matches("C", "R")


@pytest.mark.parametrize("bad_pam", ["", "N", "A" * 9, "NGX", "N-G"])
def test_validate_pam_pattern_rejects_invalid(bad_pam: str) -> None:
    with pytest.raises(ValidationError):
        validate_pam_pattern(bad_pam)


@pytest.mark.parametrize("valid_k", [0, 1, 2, 3, 4])
def test_validate_mismatch_limit_valid(valid_k: int) -> None:
    assert validate_mismatch_limit(valid_k) == valid_k


@pytest.mark.parametrize("bad_k", [-1, 5, 20, True, "2"])
def test_validate_mismatch_limit_invalid(bad_k: object) -> None:
    with pytest.raises(ValidationError):
        validate_mismatch_limit(bad_k)  # type: ignore[arg-type]


def test_validate_genome_sequence() -> None:
    assert validate_genome_sequence("acgtn", chromosome="chr1") == "ACGTN"
    with pytest.raises(ValidationError):
        validate_genome_sequence("", chromosome="chr1")
    with pytest.raises(ValidationError):
        validate_genome_sequence("ACGTZ", chromosome="chr1")


def test_sanitize_filename_prevents_traversal() -> None:
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename(r"C:\Windows\System32\my genome!.fasta") == "my_genome_.fasta"
    assert sanitize_filename("...") == "upload.fasta"
    assert sanitize_filename("\x00bad.fa") == "bad.fa"


def test_validate_identifier_name() -> None:
    assert validate_identifier_name("  chr1  ") == "chr1"
    with pytest.raises(ValidationError):
        validate_identifier_name("   ")
    with pytest.raises(ValidationError):
        validate_identifier_name("bad\nname")
