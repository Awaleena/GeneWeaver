# Running the GeneWeaver GPU Backend on Google Colab or Kaggle

Because the local development machine has no NVIDIA CUDA GPU (`AMD Radeon R3 Graphics` only), the `gpu_cuda` backend (`backend/app/engine/gpu.py`) is **not verified on this machine** and degrades gracefully locally.

To execute and verify the Numba CUDA kernel on a real NVIDIA GPU (e.g., Tesla T4 on Google Colab or Kaggle):

## 1. Enable GPU Runtime
- **Google Colab:** `Runtime` -> `Change runtime type` -> `T4 GPU` -> `Save`
- **Kaggle Notebook:** `Settings` -> `Accelerator` -> `GPU T4 x2` (or `GPU P100`)

## 2. Clone / Upload Project & Install Dependencies
```bash
!nvidia-smi
!git clone <YOUR_REPO_URL> geneweaver  # or upload & unzip geneweaver/
%cd geneweaver/backend
!pip install -q -r requirements.txt numba
```

## 3. Run the Full Test Suite (Including CUDA GPU Tests)
```bash
!pytest -v
```
When CUDA is present, `test_gpu_cuda_matches_reference_on_demo_and_random_genomes` will execute (instead of skipping) and verify exact hit-set equivalence against `search_reference`.

## 4. Quick Manual GPU Verification & Timing Snippet
```python
from pathlib import Path
from app.engine import encode_fasta, list_backends, search_gpu_cuda, search_reference
from app.utils.fasta import parse_fasta_file

print(list_backends())
encoded = encode_fasta(parse_fasta_file(Path("data/demo_genome.fasta")), genome_id="demo", name="demo")
guides = ["GCTGAATCGTACGTTAGCTA", "ACTGACTGACTGACTGACTG"]
ref = search_reference(encoded, guides, max_mismatches=4)
gpu = search_gpu_cuda(encoded, guides, max_mismatches=4, warmup=True)
print("Reference hits:", len(ref.hits), "| GPU hits:", len(gpu.hits))
print("GPU timings:", gpu.timings, "| Warmup/JIT (s):", gpu.warmup_seconds)
```

## Why Numba CUDA Was Chosen Over CuPy
1. **Bit-level kernel control:** Packing 32 DNA bases into `uint64` words with unaligned 20-nt window extraction and `cuda.popc` maps cleanly to a custom single-pass `@cuda.jit` kernel.
2. **Explicit shared memory & atomics:** Guides are cached in `cuda.shared.array` and hits are written to a compact buffer via `cuda.atomic.add` with overflow detection.
3. **Lightweight optional footprint:** `numba` is imported lazily inside `gpu.py` so local CPU-only development requires zero CUDA packages.
