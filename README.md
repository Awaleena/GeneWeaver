# GeneWeaver: GPU-Accelerated CRISPR Alignment Engine

> **Educational Disclaimer:** GeneWeaver is a computational bioinformatics search and analysis tool created strictly for educational and demonstration purposes. Results are **not** biologically or clinically validated and must **not** be used for experimental design, clinical applications, or wet-lab work.

## Overview

GeneWeaver is a CRISPR guide-RNA alignment and off-target search engine built in Python. Its core focus is high-throughput sequence analysis using:

- **2-bit packed DNA sequence encoding** (`uint64` / bit-packed representations with explicit ambiguous-base `N` masking)
- **PAM site scanning** (forward and reverse-complement strands, defaulting to SpCas9 `NGG`)
- **Mismatch-tolerant protospacer alignment** using bitwise XOR + popcount
- **Three execution backends** behind a unified interface:
  1. Pure-Python reference backend (ground truth)
  2. Vectorized CPU backend (NumPy)
  3. CUDA GPU backend (optional Numba CUDA / CuPy; degrades gracefully when no NVIDIA GPU is present)
- **Honest benchmarking & optimization** across backends and multi-guide batches

## Project Status

- **Current Phase:** Phase 1 — Project setup, environment & GPU inspection, minimal runnable FastAPI skeleton.
- **GPU Status on Local Dev Machine:** No NVIDIA CUDA GPU, driver, or toolkit detected (AMD Radeon R3 Graphics only). The GPU backend will be implemented behind an optional import with graceful fallback and Colab/Kaggle execution instructions.

## Tech Stack

- **Backend:** Python 3.14, FastAPI, Pydantic, Uvicorn
- **Numerics / GPU:** NumPy (CPU vectorized), Numba CUDA (planned optional GPU backend)
- **Database:** SQLite + SQLAlchemy
- **Testing:** pytest, httpx
- **Frontend:** Lightweight HTML/CSS/JS dashboard served via FastAPI (Node.js is not required)

## Quick Start (Phase 1)

From `geneweaver/backend`:

```powershell
# Run tests
.\.venv\Scripts\python.exe -m pytest

# Start the API server
.\.venv\Scripts\python.exe main.py
```

Then visit:
- Health check: http://127.0.0.1:8000/health
- Swagger UI: http://127.0.0.1:8000/docs
