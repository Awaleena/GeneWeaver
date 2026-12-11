"""Tests for scoring model and multi-guide batching (Phase 7)."""

import json
from pathlib import Path

import pytest

from app.engine.encoding import encode_fasta
from app.engine.registry import run_search, run_search_per_guide
from app.engine.scoring import (
    SCORING_DISCLAIMER,
    SCORING_MODEL_NAME,
    compute_simplified_score,
    count_seed_mismatches,
    summarize_hits,
)
from app.models.domain import BackendType
from app.utils.fasta import parse_fasta_file
from app.utils.synthetic import PlantedSite, generate_synthetic_genome

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_simplified_scoring_distal_vs_seed_and_monotonicity() -> None:
    assert compute_simplified_score([]) == 1.0
    distal_1 = compute_simplified_score([0])
    seed_boundary = compute_simplified_score([8])
    seed_proximal = compute_simplified_score([19])
    two_seed = compute_simplified_score([17, 19])

    assert 0.0 < two_seed < seed_proximal < seed_boundary < distal_1 < 1.0
    assert count_seed_mismatches([0, 7]) == 0
    assert count_seed_mismatches([0, 8, 19]) == 2


def test_scoring_consistency_across_backends_and_summary() -> None:
    parsed = parse_fasta_file(DATA_DIR / "demo_genome.fasta")
    encoded = encode_fasta(parsed, genome_id="demo", name="demo")
    demo_meta = json.loads((DATA_DIR / "demo_guides.json").read_text(encoding="utf-8"))
    alpha = demo_meta["guides"][0]["sequence"]

    ref_res = run_search(BackendType.REFERENCE, encoded, [alpha], guide_ids=["alpha"], max_mismatches=4)
    cpu_res = run_search(BackendType.CPU_NUMPY, encoded, [alpha], guide_ids=["alpha"], max_mismatches=4)

    ref_scores = sorted((h.position, h.strand, h.score, h.seed_mismatches) for h in ref_res.hits)
    cpu_scores = sorted((h.position, h.strand, h.score, h.seed_mismatches) for h in cpu_res.hits)
    assert ref_scores == cpu_scores
    assert ref_res.hits[0].score == 1.0  # 0-mm exact match

    summary = summarize_hits(cpu_res.hits, max_mismatches=4)
    assert summary.total_hits == 5
    assert summary.exact_matches == 1
    assert summary.mismatch_histogram == {0: 1, 1: 1, 2: 1, 3: 1, 4: 1}
    assert summary.scoring_model == SCORING_MODEL_NAME
    assert "not biologically validated" in summary.disclaimer.lower()
    assert "not a published" in SCORING_DISCLAIMER.lower()


@pytest.mark.parametrize("num_guides", [1, 10, 100, 1000])
def test_multi_guide_batching_scales_up_to_1000_guides(num_guides: int) -> None:
    guides_fasta = generate_synthetic_genome(chrom_lengths=[20] * num_guides, seed=1234 + num_guides)
    guides = [c.sequence for c in guides_fasta.chromosomes]
    guide_ids = [f"g_{i}" for i in range(num_guides)]

    # Plant exact hits for first and last guide in batch
    planted = [
        PlantedSite(chromosome_index=0, position=20, sequence=guides[0] + "AGG"),
        PlantedSite(chromosome_index=0, position=80, sequence=guides[-1] + "TGG"),
    ]
    genome = generate_synthetic_genome(
        chrom_lengths=[5000],
        seed=555,
        n_fraction=0.02,
        planted_sites=planted,
    )
    encoded = encode_fasta(genome, genome_id=f"batch-{num_guides}", name="batch")

    res = run_search(
        BackendType.CPU_NUMPY,
        encoded,
        guides,
        guide_ids=guide_ids,
        pam="NGG",
        max_mismatches=2,
    )
    found_pairs = {(h.guide_id, h.position, h.mismatches) for h in res.hits}
    assert ("g_0", 20, 0) in found_pairs
    assert (f"g_{num_guides - 1}", 80, 0) in found_pairs


def test_batched_single_pass_matches_per_guide_baseline() -> None:
    guides_fasta = generate_synthetic_genome(chrom_lengths=[20] * 25, seed=321)
    guides = [c.sequence for c in guides_fasta.chromosomes]
    guide_ids = [f"g_{i}" for i in range(25)]

    genome = generate_synthetic_genome(
        chrom_lengths=[2000, 1500],
        seed=654,
        n_fraction=0.03,
        planted_sites=[
            PlantedSite(chromosome_index=0, position=100, sequence=guides[3] + "AGG"),
            PlantedSite(chromosome_index=1, position=200, sequence=guides[19] + "CGG"),
        ],
    )
    encoded = encode_fasta(genome, genome_id="cmp", name="cmp")

    batched = run_search(
        BackendType.CPU_NUMPY, encoded, guides, guide_ids=guide_ids, pam="NGG", max_mismatches=4
    )
    per_guide = run_search_per_guide(
        BackendType.CPU_NUMPY, encoded, guides, guide_ids=guide_ids, pam="NGG", max_mismatches=4
    )

    sig = lambda hits: {
        (h.guide_id, h.chromosome, h.position, h.strand, h.mismatches, h.score) for h in hits
    }
    assert sig(batched.hits) == sig(per_guide.hits)
    assert batched.skipped_n_sites == per_guide.skipped_n_sites
    assert len(batched.hits) >= 2
