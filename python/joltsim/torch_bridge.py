from __future__ import annotations

from typing import Any

import numpy as np


def to_torch(
    array: np.ndarray,
    device: str | Any = "cuda",
    non_blocking: bool = True,
    copy: bool = True,
):
    """Convert a NumPy array to a PyTorch tensor, using pinned host memory for async CUDA transfer.

    PyTorch is imported lazily so `import joltsim` never fails when torch is not installed.
    By default (`copy=True`), CPU tensors are cloned so CPU and CUDA outputs share the same
    snapshot semantics rather than aliasing mutable simulation buffers.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for joltsim.to_torch(). Install with `pip install joltsim[rl]`."
        ) from exc

    arr = np.ascontiguousarray(array)
    cpu_tensor = torch.from_numpy(arr)
    dev = torch.device(device)

    if dev.type == "cpu" or (dev.type == "cuda" and not torch.cuda.is_available()):
        return cpu_tensor.clone() if copy else cpu_tensor

    if dev.type == "cuda":
        return cpu_tensor.pin_memory().to(device=dev, non_blocking=non_blocking)

    return cpu_tensor.to(device=dev, non_blocking=non_blocking)
