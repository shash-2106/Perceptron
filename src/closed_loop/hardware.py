"""Hardware detection, explicit device resolution, memory telemetry, and OOM recovery helpers."""
from __future__ import annotations

import gc
import os
import platform
import resource
import sys
from typing import Any

import psutil
import torch


def detect_hardware() -> dict[str, Any]:
    """Inspect available compute devices and host memory without mutating state."""
    cuda_available = bool(torch.cuda.is_available())
    mps_built = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_built())
    mps_available = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())

    available = ["cpu"]
    if mps_available:
        available.insert(0, "mps")
    if cuda_available:
        available.insert(0, "cuda")

    recommended = "cuda" if cuda_available else ("mps" if mps_available else "cpu")
    total_ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 2)
    unified_memory = platform.system() == "Darwin"

    cuda_name = None
    cuda_vram_gb = None
    if cuda_available:
        try:
            cuda_name = torch.cuda.get_device_name(0)
            cuda_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        except Exception:
            pass

    # Account for 16 GB unified memory (shared across OS, weights, activations, and image buffers).
    if cuda_available and cuda_vram_gb is not None:
        safe_batch_cap = 16 if cuda_vram_gb >= 12.0 else (8 if cuda_vram_gb >= 6.0 else 4)
    elif total_ram_gb <= 16.5:
        safe_batch_cap = 8
    else:
        safe_batch_cap = 16

    return {
        "os": platform.system(),
        "arch": platform.machine(),
        "cpu_count": os.cpu_count() or 1,
        "total_ram_gb": total_ram_gb,
        "unified_memory": unified_memory,
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_device_name": cuda_name,
        "cuda_vram_gb": cuda_vram_gb,
        "mps_built": mps_built,
        "mps_available": mps_available,
        "available_devices": available,
        "recommended_device": recommended,
        "safe_batch_cap": safe_batch_cap,
    }


def _normalize_device(requested: str | None) -> str:
    if requested is None:
        return "auto"
    val = str(requested).strip().lower()
    return val or "auto"


def resolve_device(requested: str | None = None) -> dict[str, Any]:
    """Resolve an explicit or automatic device request.

    Never silently falls back from an unavailable explicit device; raises ValueError instead.
    """
    hw = detect_hardware()
    req = _normalize_device(requested)

    if req == "auto":
        return {
            "requested": "auto",
            "device": hw["recommended_device"],
            "override": False,
            "reason": f"auto-detected {hw['recommended_device']}",
            "hardware": hw,
        }

    if req == "cpu":
        return {
            "requested": "cpu",
            "device": "cpu",
            "override": True,
            "reason": "explicitly requested cpu",
            "hardware": hw,
        }

    if req == "mps":
        if not hw["mps_available"]:
            raise ValueError(
                f"Requested device 'mps' is not available on this machine "
                f"(mps_built={hw['mps_built']}, available={hw['available_devices']})."
            )
        return {
            "requested": "mps",
            "device": "mps",
            "override": True,
            "reason": "explicitly requested mps",
            "hardware": hw,
        }

    if req == "cuda" or req.startswith("cuda:") or req.isdigit():
        if not hw["cuda_available"]:
            raise ValueError(
                f"Requested device {requested!r} is not available on this machine "
                f"(cuda_available=False, available={hw['available_devices']})."
            )
        if req.startswith("cuda:"):
            idx = int(req.split(":", 1)[1])
            if idx < 0 or idx >= torch.cuda.device_count():
                raise ValueError(f"Requested CUDA device index {idx} out of range (count={torch.cuda.device_count()}).")
        elif req.isdigit():
            idx = int(req)
            if idx < 0 or idx >= torch.cuda.device_count():
                raise ValueError(f"Requested CUDA device index {idx} out of range (count={torch.cuda.device_count()}).")
        return {
            "requested": req,
            "device": req,
            "override": True,
            "reason": f"explicitly requested {req}",
            "hardware": hw,
        }

    raise ValueError(f"Unsupported device {requested!r}; expected 'auto', 'cpu', 'mps', or 'cuda'.")


def peak_memory_mb(device: str | None = None) -> float:
    """Return peak process or accelerator memory in MiB."""
    rss_mb = psutil.Process().memory_info().rss / (1024 ** 2)
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports kilobytes.
    ru_mb = ru / (1024 ** 2) if sys.platform == "darwin" else ru / 1024.0
    host_peak = max(rss_mb, ru_mb)

    dev = (device or "").lower()
    if (dev.startswith("cuda") or dev.isdigit()) and torch.cuda.is_available():
        try:
            cuda_peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
            return round(max(host_peak, cuda_peak), 2)
        except Exception:
            pass
    if dev == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        try:
            mps_alloc = torch.mps.current_allocated_memory() / (1024 ** 2)
            return round(max(host_peak, mps_alloc), 2)
        except Exception:
            pass
    return round(host_peak, 2)


def clear_device_cache(device: str | None = None) -> None:
    """Release accelerator and Python memory caches after an OOM or run."""
    gc.collect()
    dev = (device or "").lower()
    if (dev.startswith("cuda") or dev.isdigit()) and torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    if dev == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def is_oom_error(exc: BaseException) -> bool:
    """Detect CUDA, MPS, or host out-of-memory exceptions."""
    if isinstance(exc, MemoryError):
        return True
    cuda_oom = getattr(torch.cuda, "OutOfMemoryError", None)
    if cuda_oom is not None and isinstance(exc, cuda_oom):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in (
        "out of memory",
        "cuda error: out of memory",
        "mps backend out of memory",
        "not enough memory",
        "cannot allocate memory",
    ))
