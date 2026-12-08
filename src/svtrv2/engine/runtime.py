"""Device selection, reproducibility, and mixed-precision policy.

Covers the cases the engine actually runs on: CPU, a discrete CUDA GPU,
and unified-memory parts (GB10 / DGX Spark).  No silent fallbacks -- a
``cuda`` request that cannot be fulfilled raises so the operator sees it
rather than discovering it from the loss curve.
"""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch


def seed_all(seed: int = 42) -> None:
    """Seed Python, NumPy and torch, and set TF32 matmul precision high."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # cudnn.benchmark picks the fastest kernel per shape; our batches
        # are single-bin, so there are only len(bins) distinct shapes.
        torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")


def resolve_device(device: str | None = None) -> torch.device:
    """``auto`` picks CUDA when present, otherwise CPU; explicit requests are verified."""
    if device and device != "auto":
        d = torch.device(device)
        if d.type not in {"cpu", "cuda"}:
            raise ValueError("device must be auto, cpu, cuda, or cuda:N")
        if d.type == "cuda" and not torch.cuda.is_available():
            raise ValueError(
                "CUDA was requested but is unavailable; use device=cpu or device=auto"
            )
        if (
            d.type == "cuda"
            and d.index is not None
            and d.index >= torch.cuda.device_count()
        ):
            raise ValueError(
                f"{device} was requested but only {torch.cuda.device_count()} CUDA device(s) exist"
            )
        return d
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def describe_device(device: torch.device) -> dict[str, Any]:
    """Name, memory and precision of the device a run will use."""
    if device.type != "cuda":
        return {
            "kind": device.type,
            "name": "cpu",
            "total_gib": 0.0,
            "bf16": False,
            "unified_memory": False,
        }
    idx = device.index if device.index is not None else 0
    props = torch.cuda.get_device_properties(idx)
    total_gib = props.total_memory / (1024**3)
    # GB10 / DGX Spark present their shared system RAM as "GPU" memory;
    # ``multi_processor_count`` is in the single digits on those parts,
    # against 80+ on a dGPU.  Anything with very few SMs and a huge
    # advertised memory pool is treated as unified.
    unified = bool(
        getattr(props, "multi_processor_count", 0) <= 48 and total_gib >= 32.0
    )
    return {
        "kind": "cuda",
        "name": props.name,
        "index": idx,
        "total_gib": float(total_gib),
        "bf16": bool(torch.cuda.is_bf16_supported()),
        "unified_memory": unified,
        "sm_count": int(getattr(props, "multi_processor_count", 0)),
    }


def amp_dtype(cfg: dict[str, Any], device: torch.device) -> torch.dtype:
    """bf16 on Ampere+ CUDA parts; fp16 otherwise when AMP is on; fp32 on CPU."""
    if device.type != "cuda":
        return torch.float32
    want = cfg.get("amp_dtype", "bf16")
    if want == "bf16" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def gpu_memory_gib(device: torch.device) -> float:
    """Current free memory in GiB for ``device``; 0 for CPU."""
    if device.type != "cuda":
        return 0.0
    idx = device.index if device.index is not None else 0
    free, _ = torch.cuda.mem_get_info(idx)
    return free / (1024**3)


def capture_rng_state() -> dict[str, Any]:
    """RNG state for resume: Python, NumPy, torch (CPU and CUDA)."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any] | None) -> None:
    """Install an RNG snapshot captured by ``capture_rng_state``."""
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def thread_defaults() -> None:
    """Keep OpenCV and torch out of each other's way inside dataloader workers."""
    try:
        import cv2

        cv2.setNumThreads(0)
    except ImportError:
        pass
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
