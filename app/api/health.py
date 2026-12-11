"""Health and runtime environment inspection endpoints."""

import importlib.util
import platform
import shutil
import subprocess
from typing import Any

from fastapi import APIRouter

from app.core.config import settings

router = APIRouter(tags=["health"])


def probe_gpu_environment() -> dict[str, Any]:
    """Detect optional GPU libraries and CUDA driver availability safely."""
    numba_installed = importlib.util.find_spec("numba") is not None
    cupy_installed = importlib.util.find_spec("cupy") is not None
    nvidia_smi_path = shutil.which("nvidia-smi")

    cuda_available = False
    gpu_name: str | None = None
    reason = "No NVIDIA CUDA driver or optional GPU library detected."

    if nvidia_smi_path:
        try:
            proc = subprocess.run(
                [nvidia_smi_path, "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                gpu_name = proc.stdout.strip().splitlines()[0]
        except OSError:
            gpu_name = None

    if numba_installed:
        try:
            from numba import cuda  # type: ignore

            cuda_available = bool(cuda.is_available())
            if cuda_available and gpu_name is None:
                gpu_name = str(cuda.get_current_device().name)
            if cuda_available:
                reason = "Numba CUDA is available."
        except Exception as exc:  # pragma: no cover - hardware dependent
            reason = f"Numba installed, but CUDA unavailable: {exc}"
    elif cupy_installed:
        try:
            import cupy  # type: ignore

            cuda_available = cupy.cuda.runtime.getDeviceCount() > 0
            if cuda_available:
                reason = "CuPy CUDA is available."
        except Exception as exc:  # pragma: no cover - hardware dependent
            reason = f"CuPy installed, but CUDA unavailable: {exc}"

    return {
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "numba_installed": numba_installed,
        "cupy_installed": cupy_installed,
        "nvidia_smi_found": nvidia_smi_path is not None,
        "message": reason,
    }


@router.get("/health")
def health_check() -> dict[str, Any]:
    """Return service health, runtime info, and educational disclaimer."""
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
        "environment": settings.environment,
        "python_version": platform.python_version(),
        "gpu": probe_gpu_environment(),
        "disclaimer": (
            "Educational bioinformatics tool only. Results are not validated for "
            "experimental design or clinical use."
        ),
    }
