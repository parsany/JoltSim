"""Sphinx configuration for JoltSim documentation."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as pkg_version
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

project = "JoltSim"
author = "JoltSim Contributors"
copyright = "2026, JoltSim Contributors (Apache-2.0)"

try:
    release = pkg_version("joltsim")
except PackageNotFoundError:
    import tomllib

    release = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]

version = ".".join(release.split(".")[:2])

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_autodoc_typehints",
]

myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "dollarmath",
    "amsmath",
]
myst_heading_anchors = 3

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

autodoc_member_order = "bysource"
autodoc_typehints = "description"
napoleon_google_docstring = True
napoleon_numpy_docstring = True

html_theme = "furo"
html_title = f"JoltSim {release}"
html_theme_options = {
    "source_repository": "https://github.com/parsany/JoltSim/",
    "source_branch": "main",
    "source_directory": "docs/",
}

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
