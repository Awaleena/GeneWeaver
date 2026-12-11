"""Tests for deterministic synthetic genome generation (Phase 2)."""

import pytest

from app.core.exceptions import PayloadTooLargeError, ValidationError
from app.utils.synthetic import PlantedSite, generate_synthetic_genome


def test_synthetic_genome_is_deterministic() -> None:
    g1 = generate_synthetic_genome(total_length=5000, num_chromosomes=3, seed=123, n_fraction=0.05)
    g2 = generate_synthetic_genome(total_length=5000, num_chromosomes=3, seed=123, n_fraction=0.05)
    g3 = generate_synthetic_genome(total_length=5000, num_chromosomes=3, seed=124, n_fraction=0.05)

    assert g1.total_length == 5000
    assert [c.length for c in g1.chromosomes] == [1667, 1667, 1666]
    assert [c.offset for c in g1.chromosomes] == [0, 1667, 3334]
    assert g1.concatenated_sequence() == g2.concatenated_sequence()
    assert g1.concatenated_sequence() != g3.concatenated_sequence()
    assert g1.total_n_count > 0


def test_synthetic_genome_planted_sites() -> None:
    target = "GCTGAATCGTACGTTAGCTAAGG"
    genome = generate_synthetic_genome(
        chrom_lengths=[100, 120],
        seed=7,
        planted_sites=[PlantedSite(chromosome_index=1, position=25, sequence=target)],
    )
    assert genome.chromosomes[1].sequence[25 : 25 + len(target)] == target


@pytest.mark.parametrize(
    "kwargs",
    [
        {"total_length": 0},
        {"total_length": 100, "num_chromosomes": 0},
        {"total_length": 10, "num_chromosomes": 20},
        {"total_length": 100, "n_fraction": 0.75},
        {"total_length": 100, "gc_content": 0.95},
    ],
)
def test_synthetic_genome_rejects_invalid_params(kwargs: dict) -> None:
    with pytest.raises(ValidationError):
        generate_synthetic_genome(**kwargs)


def test_synthetic_genome_rejects_oversized_length() -> None:
    with pytest.raises(PayloadTooLargeError):
        generate_synthetic_genome(total_length=300_000_000)
