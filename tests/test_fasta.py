"""Tests for lightweight FASTA parsing and demo genome integrity (Phase 2)."""

import json
from pathlib import Path

import pytest

from app.core.exceptions import FastaParseError, PayloadTooLargeError
from app.utils.fasta import parse_fasta_bytes, parse_fasta_file, parse_fasta_text, write_fasta_file

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_parse_valid_multiline_fasta() -> None:
    raw = ">chr1 description ignored\nacgt\nACGTN\n\n>chr2\nTTTTGGGG\n"
    parsed = parse_fasta_text(raw)
    assert parsed.total_length == 17
    assert parsed.total_n_count == 1
    assert [c.name for c in parsed.chromosomes] == ["chr1", "chr2"]
    assert parsed.chromosomes[0].offset == 0
    assert parsed.chromosomes[0].length == 9
    assert parsed.chromosomes[0].n_count == 1
    assert parsed.chromosomes[1].offset == 9
    assert parsed.chromosomes[1].sequence == "TTTTGGGG"


@pytest.mark.parametrize(
    "bad_fasta",
    [
        "",
        "   \n\t\n",
        "ACGTACGT\n",
        ">\nACGT\n",
        ">chr1\n\n>chr2\nACGT\n",
        ">chr1\nACGT\n>chr1\nTTTT\n",
        ">chr1\nACGX\n",
    ],
)
def test_parse_invalid_fasta_raises(bad_fasta: str) -> None:
    with pytest.raises(FastaParseError):
        parse_fasta_text(bad_fasta)


def test_parse_fasta_size_limit_and_encoding() -> None:
    with pytest.raises(PayloadTooLargeError):
        parse_fasta_bytes(b">chr1\n" + b"A" * 100, max_bytes=50)
    with pytest.raises(FastaParseError):
        parse_fasta_bytes(b"\xff\xfe>chr1\nACGT")


def test_write_and_read_fasta_roundtrip(tmp_path: Path) -> None:
    out_path = tmp_path / "roundtrip.fasta"
    write_fasta_file(out_path, [("chrA", "ACGT" * 25), ("chrB", "NNTTAA")], line_width=40)
    parsed = parse_fasta_file(out_path)
    assert parsed.total_length == 106
    assert parsed.total_n_count == 2
    assert parsed.chromosomes[0].sequence == "ACGT" * 25
    assert parsed.chromosomes[1].sequence == "NNTTAA"


def test_demo_genome_and_expected_planted_sites_match_by_eye() -> None:
    """Verify every planted site in demo_genome.fasta matches demo_guides.json exactly."""
    parsed = parse_fasta_file(DATA_DIR / "demo_genome.fasta")
    demo_meta = json.loads((DATA_DIR / "demo_guides.json").read_text(encoding="utf-8"))

    by_name = {c.name: c.sequence for c in parsed.chromosomes}
    guides = {g["name"]: g["sequence"] for g in demo_meta["guides"]}
    complement = str.maketrans("ACGTN", "TGCAN")

    def revcomp(seq: str) -> str:
        return seq.translate(complement)[::-1]

    for guide_name, sites in demo_meta["expected_planted_sites"].items():
        if guide_name == "skipped_n_site":
            chrom_seq = by_name[sites["chromosome"]]
            start = sites["protospacer_start"]
            assert "N" in chrom_seq[start : start + 20]
            assert chrom_seq[start + 21 : start + 23] == "GG"
            continue

        guide_seq = guides[guide_name]
        for site in sites:
            chrom_seq = by_name[site["chromosome"]]
            start = site["protospacer_start"]
            if site["strand"] == "+":
                protospacer = chrom_seq[start : start + 20]
                pam = chrom_seq[start + 20 : start + 23]
            else:
                pam = revcomp(chrom_seq[start - 3 : start])
                protospacer = revcomp(chrom_seq[start : start + 20])

            assert pam == site["pam"]
            mismatches = [i for i in range(20) if protospacer[i] != guide_seq[i]]
            assert len(mismatches) == site["mismatches"]
            assert mismatches == site["mismatch_positions"]
