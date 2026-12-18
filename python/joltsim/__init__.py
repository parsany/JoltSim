from importlib.metadata import PackageNotFoundError, version as _pkg_version

from joltsim._core import (
    CONTACT_DTYPE,
    RAY_HIT_DTYPE,
    ArticulationDesc,
    BodyDesc,
    ClosestPointResult,
    JointDesc,
    JointType,
    MotorConfig,
    MotorMode,
    RuntimeConstraintDesc,
    RuntimeConstraintType,
    ShapeDesc,
    ShapeType,
    SiteDesc,
    SoftBendType,
    SoftBodyDesc,
    SolverConfig,
    VecWorld,
    World,
)
from joltsim.assets import get_asset_path
from joltsim.mjcf import MjcfModel, load_mjcf
from joltsim.sdf import SdfModel, load_sdf
from joltsim.torch_bridge import to_torch
from joltsim.urdf import UrdfModel, load_urdf

try:
    __version__ = _pkg_version("joltsim")
except PackageNotFoundError:
    from pathlib import Path
    import tomllib

    _pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    __version__ = (
        tomllib.loads(_pyproject.read_text(encoding="utf-8"))["project"]["version"]
        if _pyproject.is_file()
        else "0.0.0"
    )

__all__ = [
    "__version__",
    "CONTACT_DTYPE",
    "RAY_HIT_DTYPE",
    "ArticulationDesc",
    "BodyDesc",
    "ClosestPointResult",
    "JointDesc",
    "JointType",
    "MjcfModel",
    "MotorConfig",
    "MotorMode",
    "RuntimeConstraintDesc",
    "RuntimeConstraintType",
    "SdfModel",
    "ShapeDesc",
    "ShapeType",
    "SiteDesc",
    "SoftBendType",
    "SoftBodyDesc",
    "SolverConfig",
    "UrdfModel",
    "VecWorld",
    "World",
    "get_asset_path",
    "load_mjcf",
    "load_sdf",
    "load_urdf",
    "to_torch",
]
