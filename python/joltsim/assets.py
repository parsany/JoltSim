from __future__ import annotations

from importlib import resources
from pathlib import Path


def get_asset_path(rel_path: str) -> Path:
    """Resolve a bundled asset path inside `joltsim/assets/`."""
    base = Path(str(resources.files("joltsim").joinpath("assets"))).resolve()
    raw = Path(rel_path)
    if raw.is_absolute():
        raise ValueError(f"Asset path must be relative to assets root: {rel_path}")
    candidate = (base / raw).resolve()
    if not candidate.is_relative_to(base):
        raise ValueError(f"Asset path escapes assets directory: {rel_path}")
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Bundled asset not found: {rel_path} (searched {base})")
