from __future__ import annotations

import numpy as np


def to_torch(
    array: np.ndarray,
    device: str = "cuda",
    non_blocking: bool = True,
):
    """Convert a NumPy array to a PyTorch tensor, using pinned host memory for async CUDA transfer.

    PyTorch is imported lazily so `import joltsim` never fails when torch is not installed.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for joltsim.to_torch(). Install with `pip install joltsim[rl]`."
        ) from exc

    arr = np.ascontiguousarray(array)
    cpu_tensor = torch.from_numpy(arr)

    if device == "cpu" or (device.startswith("cuda") and not torch.cuda.is_available()):
        return cpu_tensor if device == "cpu" else cpu_tensor.to("cpu")

    if device.startswith("cuda"):
        return cpu_tensor.pin_memory().to(device=device, non_blocking=non_blocking)

    return cpu_tensor.to(device=device, non_blocking=non_blocking)
