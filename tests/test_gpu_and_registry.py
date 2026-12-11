"""Tests for GPU backend graceful fallback, overflow retry, registry, and optional CUDA runs (Phase 6)."""

import json
from pathlib import Path

import pytest

from app.core.exceptions import BackendUnavailableError, GeneWeaverError
from app.engine.encoding import encode_fasta
from app.engine.gpu import probe_gpu_backend, run_with_overflow_retry, search_gpu_cuda
from app.engine.reference import search_reference
from app.engine.registry import get_backend_info, list_backends, run_search
from app.models.domain import BackendType
from app.utils.fasta import parse_fasta_file
from app.utils.synthetic import PlantedSite, generate_synthetic_genome

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
GPU_CAP = probe_gpu_backend()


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


def test_registry_lists_all_three_backends() -> None:
    backends = list_backends()
    ids = [b.id for b in backends]
    assert ids == [BackendType.REFERENCE, BackendType.CPU_NUMPY, BackendType.GPU_CUDA]

    ref_info = get_backend_info(BackendType.REFERENCE)
    cpu_info = get_backend_info(BackendType.CPU_NUMPY)
    gpu_info = get_backend_info(BackendType.GPU_CUDA)

    assert ref_info.available is True
    assert cpu_info.available is True
    assert gpu_info.available is GPU_CAP.available
    assert gpu_info.verified_on_host is GPU_CAP.verified_on_host


def test_gpu_unavailable_degrades_gracefully() -> None:
    if GPU_CAP.available:
        pytest.skip("CUDA GPU is actually available on this host.")

    parsed = parse_fasta_file(DATA_DIR / "demo_genome.fasta")
    encoded = encode_fasta(parsed)
    with pytest.raises(BackendUnavailableError) as exc_info:
        search_gpu_cuda(encoded, ["GCTGAATCGTACGTTAGCTA"], pam="NGG", max_mismatches=2)
    assert "not verified on this machine" in str(exc_info.value).lower()

    with pytest.raises(BackendUnavailableError):
        run_search(BackendType.GPU_CUDA, encoded, ["GCTGAATCGTACGTTAGCTA"])


def test_output_buffer_overflow_retry_never_drops_hits() -> None:
    """Verify overflow detection re-launches with a larger buffer and returns all hits."""
    observed_capacities: list[int] = []
    actual_hits = list(range(250))

    def fake_launch(capacity: int) -> tuple[int, list[int]]:
        observed_capacities.append(capacity)
        if len(actual_hits) <= capacity:
            return len(actual_hits), actual_hits
        return len(actual_hits), actual_hits[:capacity]

    payload, attempts = run_with_overflow_retry(fake_launch, initial_capacity=32, max_capacity=1000)
    assert payload == actual_hits
    assert attempts >= 2
    assert observed_capacities[0] == 32
    assert observed_capacities[-1] >= 250


def test_output_buffer_overflow_exceeding_max_raises_explicit_error() -> None:
    def huge_launch(capacity: int) -> tuple[int, list[int]]:
        return 5000, []

    with pytest.raises(GeneWeaverError) as exc_info:
        run_with_overflow_retry(huge_launch, initial_capacity=16, max_capacity=1000)
    assert exc_info.value.code == "gpu_buffer_limit_exceeded"


def test_registry_run_search_reference_and_cpu_identical() -> None:
    parsed = parse_fasta_file(DATA_DIR / "demo_genome.fasta")
    encoded = encode_fasta(parsed, genome_id="demo", name="demo")
    demo_meta = json.loads((DATA_DIR / "demo_guides.json").read_text(encoding="utf-8"))
    guides = [g["sequence"] for g in demo_meta["guides"]]
    guide_ids = [g["name"] for g in demo_meta["guides"]]

    ref_res = run_search(
        BackendType.REFERENCE, encoded, guides, guide_ids=guide_ids, pam="NGG", max_mismatches=4
    )
    cpu_res = run_search(
        BackendType.CPU_NUMPY, encoded, guides, guide_ids=guide_ids, pam="NGG", max_mismatches=4
    )
    assert _hit_signature_set(ref_res.hits) == _hit_signature_set(cpu_res.hits)


@pytest.mark.skipif(not GPU_CAP.available, reason=GPU_CAP.message)
def test_gpu_cuda_matches_reference_on_demo_and_random_genomes() -> None:  # pragma: no cover - GPU only
    parsed = parse_fasta_file(DATA_DIR / "demo_genome.fasta")
    encoded = encode_fasta(parsed, genome_id="demo", name="demo")
    demo_meta = json.loads((DATA_DIR / "demo_guides.json").read_text(encoding="utf-8"))
    guides = [g["sequence"] for g in demo_meta["guides"]]
    guide_ids = [g["name"] for g in demo_meta["guides"]]

    ref_res = search_reference(encoded, guides, guide_ids=guide_ids, pam="NGG", max_mismatches=4)
    gpu_res = search_gpu_cuda(encoded, guides, guide_ids=guide_ids, pam="NGG", max_mismatches=4, warmup=True)

    assert _hit_signature_set(gpu_res.hits) == _hit_signature_set(ref_res.hits)
    assert gpu_res.skipped_n_sites == ref_res.skipped_n_sites
    assert gpu_res.candidate_sites_scanned == ref_res.candidate_sites_scanned

    # Randomized synthetic genome equivalence check
    g_rand = generate_synthetic_genome(
        chrom_lengths=[500, 400],
        seed=77,
        n_fraction=0.05,
        planted_sites=[PlantedSite(chromosome_index=0, position=50, sequence=guides[0] + "AGG")],
    )
    enc_rand = encode_fasta(g_rand, genome_id="rand-gpu", name="rand-gpu")
    ref_rand = search_reference(enc_rand, guides, guide_ids=guide_ids, pam="NGG", max_mismatches=4)
    gpu_rand = search_gpu_cuda(enc_rand, guides, guide_ids=guide_ids, pam="NGG", max_mismatches=4)
    assert _hit_signature_set(gpu_rand.hits) == _hit_signature_set(ref_rand.hits)
    assert gpu_rand.skipped_n_sites == ref_rand.skipped_n_sites
