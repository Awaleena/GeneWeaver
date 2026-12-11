# GeneWeaver Implementation Plan

## Phases

1. **Phase 1 — Project Setup & Environment/GPU Check (Current)**
   - Inspect workspace, Python runtime, and CUDA GPU/driver/toolkit availability.
   - Establish modular repository layout, `.gitignore`, `requirements.txt`, virtual environment, logging, config, minimal FastAPI `/health` service, and initial pytest check.
2. **Phase 2 — Core Models, Validation, FASTA Parser & Synthetic Genomes**
   - Domain validation (IUPAC PAM patterns, 20-nt `A/C/G/T` guides, mismatch bounds, upload limits, filename sanitization).
   - Streaming/lightweight FASTA parser + hand-built demo genome + deterministic synthetic genome generator.
3. **Phase 3 — 2-Bit Sequence Encoding**
   - `A=00, C=01, G=10, T=11` packed into `uint64` words (32 bases/word) with separate `N`-mask, reverse complement on packed/encoded data, and encode/decode round-trip tests.
4. **Phase 4 — PAM Scan & Reference Backend**
   - Forward & reverse-complement PAM scanning, chromosome boundary exclusion, `N`-overlap skipping/counting, and pure-Python reference alignment backend.
5. **Phase 5 — CPU Vectorized Backend (NumPy) & Equivalence Tests**
   - Vectorized PAM scanning + bitwise XOR/popcount mismatch computation in NumPy; randomized cross-backend equivalence test suite.
6. **Phase 6 — GPU Backend (Optional Import & Graceful Fallback)**
   - Numba CUDA kernel (chosen over CuPy for explicit bit-level kernel control and minimal dependency footprint) behind optional import, device-resident buffers, atomic compact output buffer with overflow retry, CUDA event timing, and `pytest.mark.skipif` tests + Colab/Kaggle run guide.
7. **Phase 7 — Multi-Guide Batching & Scoring**
   - Single-pass multi-guide search batching and documented Level 1 (mismatch count, positions, seed-region mismatches) + clearly labeled Level 2 simplified position-weighted scoring.
8. **Phase 8 — Background Job System & Concurrency**
   - In-process worker queue, job lifecycle (`PENDING`, `RUNNING`, `COMPLETED`, `FAILED`, `CANCELLED`), serialized GPU access lock, cancellation, and concurrency tests.
9. **Phase 9 — Database Persistence (SQLite + SQLAlchemy)**
   - Persistent metadata for genomes, guides, jobs, bulk-inserted hits, and benchmark runs separated cleanly from engine arrays.
10. **Phase 10 — REST API (FastAPI)**
    - Endpoints for `/genomes`, `/guides`, `/jobs`, `/jobs/{job_id}/hits` (paginated/filtered), `/backends`, `/benchmarks`, `/health`, with OpenAPI docs and error handling.
11. **Phase 11 — Dashboard**
    - Clean lightweight HTML/CSS/JS dashboard served by FastAPI showing Genome, Guide, Job, Results (hit table + off-target histogram + position plot), Performance metrics, and educational disclaimer.
12. **Phase 12–15 — Testing, Benchmarking, Optimization & Integration**
    - Full pytest suite, repeatable benchmark suite (1/10/100 Mbp, 1/10/100 guides, k=2/4, CSV/JSON + matplotlib charts), profiling-driven optimization log (including ineffective optimizations), and end-to-end integration tests.
13. **Phase 16–17 — Documentation & Demo Readiness**
    - Architecture, API, Database, Algorithm docs, internship report & PPT material, limitations/future work, and step-by-step demo walkthrough.
