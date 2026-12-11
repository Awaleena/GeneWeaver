"""Cross-backend equivalence and edge-case tests for the NumPy CPU backend (Phase 5)."""

import json
from pathlib import Path

import numpy as np
import pytest

from app.core.exceptions import ValidationError
from app.engine import cpu_numpy
from app.engine.encoding import encode_fasta
from app.engine.reference import search_reference
from app.utils.fasta import parse_fasta_file, parse_fasta_text
from app.utils.synthetic import PlantedSite, generate_synthetic_genome

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
_COMP = str.maketrans("ACGTN", "TGCAN")


def _hit_signature_set(hits) -> set[tuple]:
    return {
        (
            h.guide_id,
            h.chromosome,
            h.position,
            h.strand,
            h.mismatches,
            tuple(h.mismatch_positions),
            h.site_sequence,
            h.pam_sequence,
            h.seed_mismatches,
        )
        for h in hits
    }


def test_cpu_numpy_matches_reference_on_demo_genome() -> None:
    parsed = parse_fasta_file(DATA_DIR / "demo_genome.fasta")
    encoded = encode_fasta(parsed, genome_id="demo", name="demo")
    demo_meta = json.loads((DATA_DIR / "demo_guides.json").read_text(encoding="utf-8"))
    guides = [g["sequence"] for g in demo_meta["guides"]]
    guide_ids = [g["name"] for g in demo_meta["guides"]]

    for k in (0, 1, 2, 3, 4):
        ref_res = search_reference(encoded, guides, guide_ids=guide_ids, pam="NGG", max_mismatches=k)
        cpu_res = cpu_numpy.search_cpu_numpy(
            encoded, guides, guide_ids=guide_ids, pam="NGG", max_mismatches=k
        )
        assert _hit_signature_set(cpu_res.hits) == _hit_signature_set(ref_res.hits)
        assert cpu_res.skipped_n_sites == ref_res.skipped_n_sites
        assert cpu_res.candidate_sites_scanned == ref_res.candidate_sites_scanned


@pytest.mark.parametrize("seed", [10, 21, 32, 43, 54, 65])
@pytest.mark.parametrize("pam", ["NGG", "TTTV", "NNGRRT"])
@pytest.mark.parametrize("max_mm", [0, 2, 4])
def test_cross_backend_equivalence_random_genomes_and_pams(
    seed: int,
    pam: str,
    max_mm: int,
) -> None:
    """Verify Reference and NumPy CPU backends produce identical hit sets across seeds, PAMs, and k."""
    rng = np.random.default_rng(seed)
    num_guides = 5
    guides_fasta = generate_synthetic_genome(
        chrom_lengths=[20] * num_guides,
        seed=seed + 500,
    )
    guides = [c.sequence for c in guides_fasta.chromosomes]
    guide_ids = [f"guide_{i}" for i in range(num_guides)]

    # Plant deterministic matches (0..4 mm) on both strands with matching PAMs.
    pam_example = {"NGG": "AGG", "TTTV": "TTTA", "NNGRRT": "AAGAGT"}[pam]
    g0 = list(guides[0])
    for flip_idx in range(min(max_mm, 4)):
        g0[flip_idx * 4] = "T" if g0[flip_idx * 4] != "T" else "A"
    g0_mut = "".join(g0)
    rev_g1 = guides[1].translate(_COMP)[::-1]
    rev_pam = pam_example.translate(_COMP)[::-1]

    planted = [
        PlantedSite(chromosome_index=0, position=0, sequence=guides[0] + pam_example),
        PlantedSite(chromosome_index=1, position=120, sequence=rev_pam + rev_g1),
        PlantedSite(chromosome_index=2, position=40, sequence=g0_mut + pam_example),
    ]

    parsed = generate_synthetic_genome(
        chrom_lengths=[320, 410, 290, 18],  # includes <23bp contig edge case
        seed=seed,
        n_fraction=0.04,
        planted_sites=planted,
    )
    encoded = encode_fasta(parsed)

    ref_res = search_reference(encoded, guides, guide_ids=guide_ids, pam=pam, max_mismatches=max_mm)
    cpu_res = cpu_numpy.search_cpu_numpy(
        encoded, guides, guide_ids=guide_ids, pam=pam, max_mismatches=max_mm
    )

    assert len(ref_res.hits) >= 1
    assert _hit_signature_set(cpu_res.hits) == _hit_signature_set(ref_res.hits)
    assert cpu_res.skipped_n_sites == ref_res.skipped_n_sites
    assert cpu_res.candidate_sites_scanned == ref_res.candidate_sites_scanned


def test_cpu_numpy_chunk_boundary_equivalence(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force tiny chunk size (64 bp) to stress chunk boundaries against reference."""
    monkeypatch.setattr(cpu_numpy, "_CHUNK_SITES", 64)
    monkeypatch.setattr(cpu_numpy, "_MAX_TILE_PAIRS", 16)

    guides_fasta = generate_synthetic_genome(chrom_lengths=[20] * 6, seed=888)
    guides = [c.sequence for c in guides_fasta.chromosomes]
    guide_ids = [f"g{i}" for i in range(6)]

    # Plant hits straddling chunk boundaries (around pos 60..70 and 120..135)
    g0 = guides[0]
    rev_g2 = guides[2].translate(_COMP)[::-1]
    parsed = generate_synthetic_genome(
        chrom_lengths=[250, 175],
        seed=999,
        n_fraction=0.05,
        planted_sites=[
            PlantedSite(chromosome_index=0, position=55, sequence=g0 + "TGG"),
            PlantedSite(chromosome_index=0, position=118, sequence="CCA" + rev_g2),
            PlantedSite(chromosome_index=1, position=125, sequence=g0 + "AGG"),
        ],
    )
    encoded = encode_fasta(parsed)

    ref_res = search_reference(encoded, guides, guide_ids=guide_ids, pam="NGG", max_mismatches=4)
    cpu_res = cpu_numpy.search_cpu_numpy(
        encoded, guides, guide_ids=guide_ids, pam="NGG", max_mismatches=4
    )

    assert len(ref_res.hits) >= 3
    assert _hit_signature_set(cpu_res.hits) == _hit_signature_set(ref_res.hits)
    assert cpu_res.skipped_n_sites == ref_res.skipped_n_sites
    assert cpu_res.candidate_sites_scanned == ref_res.candidate_sites_scanned


def test_cpu_numpy_many_guides_batch_and_validation() -> None:
    guides_fasta = generate_synthetic_genome(chrom_lengths=[20] * 30, seed=404)
    guides = [c.sequence for c in guides_fasta.chromosomes]
    guide_ids = [f"g{i}" for i in range(30)]

    parsed = parse_fasta_text(
        f">chrBatch\n{'A' * 15}{guides[0]}AGG{'C' * 10}CCA{guides[17].translate(_COMP)[::-1]}\n"
    )
    encoded = encode_fasta(parsed)

    ref_res = search_reference(encoded, guides, guide_ids=guide_ids, pam="NGG", max_mismatches=2)
    cpu_res = cpu_numpy.search_cpu_numpy(
        encoded, guides, guide_ids=guide_ids, pam="NGG", max_mismatches=2
    )
    assert _hit_signature_set(cpu_res.hits) == _hit_signature_set(ref_res.hits)
    assert len(cpu_res.hits) >= 2

    with pytest.raises(ValidationError):
        cpu_numpy.search_cpu_numpy(encoded, [])
