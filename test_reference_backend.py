"""Tests for PAM compilation and pure-Python reference backend (Phase 4)."""

import json
from pathlib import Path

import pytest

from app.core.exceptions import ValidationError
from app.engine.encoding import encode_fasta
from app.engine.pam import compile_pam
from app.engine.reference import search_reference
from app.utils.fasta import parse_fasta_file, parse_fasta_text
from app.utils.synthetic import generate_synthetic_genome
from app.utils.validation import iupac_matches

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
_COMP = str.maketrans("ACGTN", "TGCAN")


def _naive_string_search(
    fasta_parsed,
    guides: list[tuple[str, str]],
    pam: str,
    max_mismatches: int,
) -> tuple[set[tuple], int]:
    """Independent brute-force string oracle to validate bit-packed reference search."""
    pam_len = len(pam)
    guide_len = 20
    hits: set[tuple] = set()
    skipped_n = 0

    def pam_matches(seq: str) -> bool:
        return all(iupac_matches(b, p) for b, p in zip(seq, pam))

    for chrom in fasta_parsed.chromosomes:
        s = chrom.sequence
        n = len(s)
        # Forward
        for pos in range(0, n - (guide_len + pam_len) + 1):
            site_seq = s[pos : pos + guide_len]
            pam_seq = s[pos + guide_len : pos + guide_len + pam_len]
            # Match reference N-rule: PAM matches (with N treated as A or checked cleanly)
            if "N" in pam_seq:
                # Only count if N-replaced-by-A matched the IUPAC PAM (matching packed N->0)
                if pam_matches(pam_seq.replace("N", "A")):
                    skipped_n += 1
                continue
            if not pam_matches(pam_seq):
                continue
            if "N" in site_seq:
                skipped_n += 1
                continue
            for g_id, g_seq in guides:
                mm = [i for i in range(guide_len) if site_seq[i] != g_seq[i]]
                if len(mm) <= max_mismatches:
                    hits.add((g_id, chrom.name, pos, "+", len(mm), tuple(mm), site_seq, pam_seq))

        # Reverse
        for pos in range(pam_len, n - guide_len + 1):
            raw_pam = s[pos - pam_len : pos]
            raw_site = s[pos : pos + guide_len]
            # Packed 2-bit encoding represents N as A (00) before reverse-complementing.
            pam_rc = raw_pam.replace("N", "A").translate(_COMP)[::-1]
            if "N" in raw_pam:
                if pam_matches(pam_rc):
                    skipped_n += 1
                continue
            if not pam_matches(pam_rc):
                continue
            if "N" in raw_site:
                skipped_n += 1
                continue
            site_rc = raw_site.translate(_COMP)[::-1]
            for g_id, g_seq in guides:
                mm = [i for i in range(guide_len) if site_rc[i] != g_seq[i]]
                if len(mm) <= max_mismatches:
                    hits.add((g_id, chrom.name, pos, "-", len(mm), tuple(mm), site_rc, pam_rc))

    return hits, skipped_n


def test_compile_pam_forward_and_reverse_masks() -> None:
    pam = compile_pam("NGG")
    assert pam.length == 3
    assert pam.fwd_masks == (0b1111, 0b0100, 0b0100)  # N, G, G
    assert pam.rev_masks == (0b0010, 0b0010, 0b1111)  # C, C, N

    pam_sa = compile_pam("NNGRRT")
    assert pam_sa.length == 6
    assert pam_sa.fwd_masks[2] == 0b0100  # G
    assert pam_sa.rev_masks[3] == 0b0010  # C at reversed pos


def test_demo_genome_exact_and_mismatch_progression() -> None:
    """Verify planted hits in demo_genome.fasta for k=0,1,2,3,4 and multi-guide search."""
    parsed = parse_fasta_file(DATA_DIR / "demo_genome.fasta")
    encoded = encode_fasta(parsed, genome_id="demo", name="demo")
    demo_meta = json.loads((DATA_DIR / "demo_guides.json").read_text(encoding="utf-8"))

    alpha = demo_meta["guides"][0]["sequence"]
    beta = demo_meta["guides"][1]["sequence"]

    # k=0 -> only exact match at chrDemo1:10 (+)
    res0 = search_reference(encoded, [alpha], guide_ids=["alpha"], pam="NGG", max_mismatches=0)
    assert res0.skipped_n_sites == 1
    assert [(h.chromosome, h.position, h.strand, h.mismatches) for h in res0.hits] == [
        ("chrDemo1", 10, "+", 0),
    ]

    # k=1 -> adds chrDemo1:43 (+)
    res1 = search_reference(encoded, [alpha], guide_ids=["alpha"], pam="NGG", max_mismatches=1)
    assert [(h.chromosome, h.position, h.strand, h.mismatches) for h in res1.hits] == [
        ("chrDemo1", 10, "+", 0),
        ("chrDemo1", 43, "+", 1),
    ]
    assert res1.hits[1].mismatch_positions == [0]
    assert res1.hits[1].seed_mismatches == 0

    # k=2 -> adds chrDemo1:79 (-) with seed mismatches [17, 19]
    res2 = search_reference(encoded, [alpha], guide_ids=["alpha"], pam="NGG", max_mismatches=2)
    assert len(res2.hits) == 3
    rev_hit = res2.hits[2]
    assert (rev_hit.chromosome, rev_hit.position, rev_hit.strand, rev_hit.pam_sequence) == (
        "chrDemo1",
        79,
        "-",
        "CGG",
    )
    assert rev_hit.mismatch_positions == [17, 19]
    assert rev_hit.seed_mismatches == 2

    # k=4 -> all 5 planted alpha hits across chrDemo1 & chrDemo2
    res4 = search_reference(encoded, [alpha], guide_ids=["alpha"], pam="NGG", max_mismatches=4)
    assert [(h.chromosome, h.position, h.strand, h.mismatches) for h in res4.hits] == [
        ("chrDemo1", 10, "+", 0),
        ("chrDemo1", 43, "+", 1),
        ("chrDemo1", 79, "-", 2),
        ("chrDemo2", 13, "+", 3),
        ("chrDemo2", 49, "-", 4),
    ]

    # Multi-guide search (alpha + beta) at k=0
    res_multi = search_reference(
        encoded,
        [alpha, beta],
        guide_ids=["alpha", "beta"],
        pam="NGG",
        max_mismatches=0,
    )
    assert {(h.guide_id, h.chromosome, h.position, h.strand) for h in res_multi.hits} == {
        ("alpha", "chrDemo1", 10, "+"),
        ("beta", "chrDemo1", 109, "+"),
        ("beta", "chrDemo2", 82, "-"),
    }


def test_boundary_overlapping_palindromic_and_tiny_contigs() -> None:
    guide = "ACGTACGTACGTACGTACGT"  # palindromic (revcomp == itself)
    # Place exact match at pos=0 ('+'), overlapping GGGG PAM, and exact match at end ('-')
    # Also include a tiny contig (< 23 bp) and boundary-spanning trap.
    chr1 = guide + "GGGG" + "TTTT" + "CCA" + guide
    chr2 = "GG" + "A" * 20  # 'GG' at start must NOT wrap back into chr1
    chr_tiny = "ACGTACGG"  # 8 bp (< 23 bp)

    parsed = parse_fasta_text(f">chr1\n{chr1}\n>chr2\n{chr2}\n>chrTiny\n{chr_tiny}\n")
    encoded = encode_fasta(parsed)

    res = search_reference(encoded, [guide], guide_ids=["pal"], pam="NGG", max_mismatches=0)
    # Forward at 0 (PAM=GGG), and notice pos=1 has protospacer shifted by 1 (not 0 mm),
    # Reverse at len(chr1)-20 (PAM=TGG).
    found = [(h.chromosome, h.position, h.strand, h.pam_sequence) for h in res.hits]
    assert ("chr1", 0, "+", "GGG") in found
    assert ("chr1", len(chr1) - 20, "-", "TGG") in found
    assert len(found) == 2

    # Overlapping PAM with k=4 also catches shifted site at pos=1 (GGG PAM)
    res4 = search_reference(encoded, [guide], guide_ids=["pal"], pam="NGG", max_mismatches=4)
    assert all(h.chromosome == "chr1" for h in res4.hits)


def test_n_in_pam_and_protospacer_skipped_and_counted() -> None:
    guide = "GCTGAATCGTACGTTAGCTA"
    seq = guide + "NGG" + "ATAT" + "GCTGAATNGTACGTTAGCTA" + "AGG"
    parsed = parse_fasta_text(f">chrN\n{seq}\n")
    encoded = encode_fasta(parsed)

    res = search_reference(encoded, [guide], pam="NGG", max_mismatches=4)
    assert res.hits == []
    assert res.skipped_n_sites == 2


def test_custom_iupac_pam_tttv() -> None:
    guide = "GCTGAATCGTACGTTAGCTA"
    seq = "AAAA" + guide + "TTTA" + "TTTT" + guide + "TTTG" + "CCCC" + guide + "TTTT"
    parsed = parse_fasta_text(f">chrPam\n{seq}\n")
    encoded = encode_fasta(parsed)

    res = search_reference(encoded, [guide], pam="TTTV", max_mismatches=0)
    # TTTA matches TTTV, TTTG matches TTTV, TTTT does NOT match TTTV (V = A/C/G).
    assert [(h.position, h.pam_sequence) for h in res.hits] == [
        (4, "TTTA"),
        (32, "TTTG"),
    ]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_reference_matches_naive_string_oracle_on_random_genomes(seed: int) -> None:
    from app.utils.synthetic import PlantedSite

    # Generate 3 random guides from a separate seed
    guides_fasta = generate_synthetic_genome(chrom_lengths=[20, 20, 20], seed=seed + 100)
    guides = [(f"g{i}", c.sequence) for i, c in enumerate(guides_fasta.chromosomes)]

    # Plant exact and 2-mismatch sites on both strands to ensure non-empty hit comparisons.
    g0 = guides[0][1]
    g0_2mm = ("T" if g0[0] != "T" else "A") + g0[1:19] + ("C" if g0[19] != "C" else "G")
    rev_g1 = guides[1][1].translate(_COMP)[::-1]
    planted = [
        PlantedSite(chromosome_index=0, position=50, sequence=g0 + "AGG"),
        PlantedSite(chromosome_index=1, position=80, sequence="CCA" + rev_g1),
        PlantedSite(chromosome_index=2, position=30, sequence=g0_2mm + "TTTA"),
    ]

    parsed = generate_synthetic_genome(
        chrom_lengths=[400, 350, 250],
        seed=seed,
        n_fraction=0.05,
        planted_sites=planted,
    )
    encoded = encode_fasta(parsed)

    for pam in ("NGG", "TTTV"):
        res = search_reference(
            encoded,
            [seq for _, seq in guides],
            guide_ids=[gid for gid, _ in guides],
            pam=pam,
            max_mismatches=4,
        )
        ref_set = {
            (
                h.guide_id,
                h.chromosome,
                h.position,
                h.strand,
                h.mismatches,
                tuple(h.mismatch_positions),
                h.site_sequence,
                h.pam_sequence,
            )
            for h in res.hits
        }
        oracle_set, oracle_skipped = _naive_string_search(parsed, guides, pam, 4)
        assert len(ref_set) >= 1
        assert ref_set == oracle_set
        assert res.skipped_n_sites == oracle_skipped


def test_reference_rejects_empty_guides_or_mismatched_ids() -> None:
    encoded = encode_fasta(generate_synthetic_genome(total_length=100, seed=1))
    with pytest.raises(ValidationError):
        search_reference(encoded, [])
    with pytest.raises(ValidationError):
        search_reference(encoded, ["GCTGAATCGTACGTTAGCTA"], guide_ids=["g1", "g2"])
