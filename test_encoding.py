"""Tests for 2-bit DNA sequence encoding, N-masking, and packed reverse complement (Phase 3)."""

from pathlib import Path

import numpy as np
import pytest

from app.core.exceptions import ValidationError
from app.engine.encoding import (
    BASE_TO_CODE,
    decode_sequence,
    decode_word,
    encode_fasta,
    encode_guide_uint64,
    encode_guides_array,
    encode_sequence,
    extract_packed_window,
    reverse_complement_encoded,
    reverse_complement_word,
    window_has_n,
)
from app.utils.fasta import parse_fasta_file
from app.utils.synthetic import generate_synthetic_genome

_COMP = str.maketrans("ACGTN", "TGCAN")
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _str_revcomp(seq: str) -> str:
    return seq.translate(_COMP)[::-1]


def test_base_bit_mapping_exact() -> None:
    assert BASE_TO_CODE == {"A": 0, "C": 1, "G": 2, "T": 3}
    packed, n_mask, length = encode_sequence("ACGT")
    assert length == 4
    # A=00 (bits 0..1), C=01 (bits 2..3), G=10 (bits 4..5), T=11 (bits 6..7) => 0b11100100 = 0xE4
    assert int(packed[0]) == 0xE4
    assert int(n_mask[0]) == 0


@pytest.mark.parametrize("length", [0, 1, 4, 20, 31, 32, 33, 63, 64, 65, 130, 500])
def test_encode_decode_roundtrip_various_lengths(length: int) -> None:
    if length == 0:
        seq = ""
    else:
        parsed = generate_synthetic_genome(total_length=length, seed=100 + length, n_fraction=0.1)
        seq = parsed.chromosomes[0].sequence

    packed, n_mask, enc_len = encode_sequence(seq)
    assert enc_len == length
    assert decode_sequence(packed, n_mask, enc_len) == seq


def test_decode_subrange_with_n_mask() -> None:
    seq = "A" * 30 + "NCGTN" + "G" * 40 + "TTNAA" + "C" * 20
    packed, n_mask, length = encode_sequence(seq)
    for start, end in [(0, 35), (29, 36), (31, 75), (60, length), (0, length)]:
        assert decode_sequence(packed, n_mask, length, start=start, end=end) == seq[start:end]


def test_window_has_n_and_extract_packed_window() -> None:
    seq = "ACGT" * 10 + "N" + "TGCA" * 10  # length 81, 'N' at index 40
    packed, n_mask, _ = encode_sequence(seq)

    assert not window_has_n(n_mask, 0, 23)
    assert not window_has_n(n_mask, 17, 23)  # ends at 40 (exclusive)
    assert window_has_n(n_mask, 18, 23)      # includes index 40
    assert window_has_n(n_mask, 40, 23)      # starts at index 40
    assert not window_has_n(n_mask, 41, 23)  # starts at 41

    # Window crossing 32-base word boundary (start=25, len=20 -> 25..44, wait pick clean range 10..30 and 20..40)
    w_clean = extract_packed_window(packed, 10, 20)
    assert decode_word(w_clean, 20) == seq[10:30]

    w_cross = extract_packed_window(packed, 20, 20)
    assert decode_word(w_cross, 20) == seq[20:40]


@pytest.mark.parametrize("length", [1, 2, 3, 7, 19, 20, 23, 31, 32])
def test_reverse_complement_word_matches_string_revcomp(length: int) -> None:
    rng = np.random.default_rng(777 + length)
    seq = "".join(np.array(["A", "C", "G", "T"])[rng.integers(0, 4, size=length)])
    packed, _, _ = encode_sequence(seq)
    word = extract_packed_window(packed, 0, length)
    rc_word = reverse_complement_word(word, length)
    assert decode_word(rc_word, length) == _str_revcomp(seq)


@pytest.mark.parametrize("length", [1, 15, 32, 33, 64, 65, 100, 257])
def test_reverse_complement_encoded_arbitrary_length_with_n(length: int) -> None:
    parsed = generate_synthetic_genome(total_length=length, seed=900 + length, n_fraction=0.15)
    seq = parsed.chromosomes[0].sequence
    packed, n_mask, _ = encode_sequence(seq)

    rc_packed, rc_n_mask = reverse_complement_encoded(packed, n_mask, length)
    assert decode_sequence(rc_packed, rc_n_mask, length) == _str_revcomp(seq)


def test_encode_guide_and_batch() -> None:
    guide = "GCTGAATCGTACGTTAGCTA"
    w = encode_guide_uint64(guide)
    assert decode_word(w, 20) == guide

    arr = encode_guides_array([guide, "ACTGACTGACTGACTGACTG"])
    assert arr.dtype == np.uint64
    assert arr.shape == (2,)
    assert decode_word(int(arr[1]), 20) == "ACTGACTGACTGACTGACTG"


def test_encode_fasta_demo_genome_and_offsets() -> None:
    parsed = parse_fasta_file(DATA_DIR / "demo_genome.fasta")
    encoded = encode_fasta(parsed, genome_id="demo-1", name="demo")
    assert encoded.total_length == parsed.total_length
    assert encoded.total_n_count == parsed.total_n_count
    assert list(encoded.chrom_starts) == [0, 176]
    assert list(encoded.chrom_ends) == [176, 288]

    # Verify slices across chromosomes match parsed sequences.
    assert encoded.decode_slice(10, 23) == "GCTGAATCGTACGTTAGCTAAGG"
    assert encoded.decode_reverse_complement_slice(76, 23) == "GCTGAATCGTACGTTAGATGCGG"
    assert encoded.decode_slice(176, 13) == "TGGATATATATAT"


def test_encode_invalid_base_raises() -> None:
    with pytest.raises(ValidationError):
        encode_sequence("ACGTZ")
