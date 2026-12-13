"""Shared helpers for cross-engine validation, CSV export, and SVG plotting."""

from __future__ import annotations

import csv
import html
import importlib.metadata
import os
import platform
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def env_metadata() -> Dict[str, Any]:
    """Return hardware and installed engine versions for reproducible reports."""
    meta: Dict[str, Any] = {
        "cpu": platform.processor() or platform.machine(),
        "threads": os.cpu_count() or 1,
        "platform": platform.platform(),
        "joltsim_version": importlib.metadata.version("joltsim"),
    }
    try:
        import mujoco

        meta["mujoco_version"] = mujoco.__version__
    except Exception:
        meta["mujoco_version"] = "unavailable"
    try:
        import pybullet  # noqa: F401

        meta["pybullet_version"] = importlib.metadata.version("pybullet")
    except Exception:
        meta["pybullet_version"] = "unavailable"
    return meta


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    return float(np.sqrt(np.mean((a_arr - b_arr) ** 2)))


def max_abs(a: np.ndarray, b: np.ndarray) -> float:
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a_arr - b_arr)))


def write_csv(path: str | Path, fieldnames: Sequence[str], rows: Iterable[Dict[str, Any]]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return out


def write_pareto_svg(
    path: str | Path,
    title: str,
    x_label: str,
    y_label: str,
    series: Sequence[Dict[str, Any]],
    *,
    width: int = 760,
    height: int = 440,
) -> Path:
    """Render a multi-series XY scatter/line SVG plot with zero external dependencies.

    Each item in `series` should have:
        {"name": str, "color": str, "points": [(x, y, label_optional), ...]}
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    all_pts = [pt[:2] for s in series for pt in s.get("points", [])]
    if not all_pts:
        out.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"/>', encoding="utf-8")
        return out

    xs = [float(p[0]) for p in all_pts]
    ys = [float(p[1]) for p in all_pts]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if xmax == xmin:
        xmax = xmin + 1.0
    if ymax == ymin:
        ymax = ymin + 1.0
    xpad = 0.08 * (xmax - xmin)
    ypad = 0.12 * (ymax - ymin)
    xmin -= xpad
    xmax += xpad
    ymin = max(0.0, ymin - ypad) if min(ys) >= 0.0 else (ymin - ypad)
    ymax += ypad

    ml, mr, mt, mb = 78, 30, 52, 62
    pw = width - ml - mr
    ph = height - mt - mb

    def sx(x: float) -> float:
        return ml + (x - xmin) / (xmax - xmin) * pw

    def sy(y: float) -> float:
        return mt + ph - (y - ymin) / (ymax - ymin) * ph

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="system-ui, -apple-system, sans-serif">',
        '<rect width="100%" height="100%" fill="#0F172A"/>',
        f'<text x="{ml}" y="30" fill="#F8FAFC" font-size="16" font-weight="600">{html.escape(title)}</text>',
    ]

    # Gridlines & ticks
    for i in range(5):
        frac = i / 4.0
        gx = ml + frac * pw
        xv = xmin + frac * (xmax - xmin)
        lines.append(f'<line x1="{gx:.1f}" y1="{mt}" x2="{gx:.1f}" y2="{mt+ph}" stroke="#1E293B" stroke-width="1"/>')
        lines.append(f'<text x="{gx:.1f}" y="{mt+ph+18}" fill="#94A3B8" font-size="11" text-anchor="middle">{xv:.3g}</text>')

        gy = mt + ph - frac * ph
        yv = ymin + frac * (ymax - ymin)
        lines.append(f'<line x1="{ml}" y1="{gy:.1f}" x2="{ml+pw}" y2="{gy:.1f}" stroke="#1E293B" stroke-width="1"/>')
        lines.append(f'<text x="{ml-8}" y="{gy+4:.1f}" fill="#94A3B8" font-size="11" text-anchor="end">{yv:.3g}</text>')

    # Axes
    lines.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1.2"/>')
    lines.append(f'<text x="{ml + pw/2:.1f}" y="{height - 14}" fill="#CBD5E1" font-size="12" text-anchor="middle">{html.escape(x_label)}</text>')
    lines.append(
        f'<text x="18" y="{mt + ph/2:.1f}" fill="#CBD5E1" font-size="12" text-anchor="middle" '
        f'transform="rotate(-90 18 {mt + ph/2:.1f})">{html.escape(y_label)}</text>'
    )

    # Series
    for s in series:
        color = s.get("color", "#38BDF8")
        pts = sorted(s.get("points", []), key=lambda p: float(p[0]))
        if not pts:
            continue
        poly = " ".join(f"{sx(float(p[0])):.1f},{sy(float(p[1])):.1f}" for p in pts)
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{poly}"/>')
        for p in pts:
            px, py = sx(float(p[0])), sy(float(p[1]))
            lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.2" fill="{color}" stroke="#0F172A" stroke-width="1.2"/>')
            if len(p) > 2 and p[2]:
                lines.append(f'<text x="{px+6:.1f}" y="{py-6:.1f}" fill="#CBD5E1" font-size="10">{html.escape(str(p[2]))}</text>')

    # Legend (top-right)
    lx = ml + pw - 10
    ly = mt + 16
    for idx, s in enumerate(series):
        color = s.get("color", "#38BDF8")
        name = html.escape(str(s.get("name", f"series_{idx}")))
        y_off = ly + idx * 18
        lines.append(f'<circle cx="{lx - 110}" cy="{y_off - 4}" r="4.5" fill="{color}"/>')
        lines.append(f'<text x="{lx - 100}" y="{y_off}" fill="#E2E8F0" font-size="11">{name}</text>')

    lines.append("</svg>")
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def load_urdf_in_mujoco(
    urdf_path: str | Path,
    *,
    mesh_subdir: str = "meshes/collision",
    add_ground: bool = True,
    floating_base: bool = False,
    base_pos: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    actuated_kp: Optional[float] = None,
    actuated_kv: float = 0.0,
    joint_names_filter: Optional[Sequence[str]] = None,
):
    """Load a URDF into MuJoCo 4+ with optional ground plane, freejoint, and position actuators."""
    import mujoco

    path = Path(urdf_path)
    mesh_root = path.parent / mesh_subdir
    assets: Dict[str, bytes] = {}
    if mesh_root.is_dir():
        for f in mesh_root.rglob("*"):
            if f.is_file() and f.name not in assets:
                assets[f.name] = f.read_bytes()

    urdf_root = ET.fromstring(path.read_text(encoding="utf-8"))
    base_model = mujoco.MjModel.from_xml_string(ET.tostring(urdf_root, encoding="unicode"), assets=assets or None)
    with tempfile.NamedTemporaryFile(suffix=".xml", mode="w+", encoding="utf-8") as tmp:
        mujoco.mj_saveLastXML(tmp.name, base_model)
        xml_str = Path(tmp.name).read_text(encoding="utf-8")

    root = ET.fromstring(xml_str)
    worldbody = root.find("worldbody")
    if worldbody is not None:
        if floating_base:
            children = list(worldbody)
            for ch in children:
                worldbody.remove(ch)
            free_body = ET.SubElement(
                worldbody,
                "body",
                {"name": "free_base", "pos": f"{base_pos[0]} {base_pos[1]} {base_pos[2]}"},
            )
            ET.SubElement(free_body, "freejoint", {"name": "root_free"})
            # Pull first non-trivial inertial from URDF if MuJoCo fused root link into worldbody
            root_mass = "4.713"
            root_ipos = "0 0 0"
            root_diag = "0.02 0.04 0.05"
            for lk in urdf_root.findall("link"):
                iner = lk.find("inertial")
                if iner is not None:
                    m_el = iner.find("mass")
                    i_el = iner.find("inertia")
                    o_el = iner.find("origin")
                    if m_el is not None and float(m_el.attrib.get("value", "0")) > 0:
                        root_mass = m_el.attrib["value"]
                        if o_el is not None and "xyz" in o_el.attrib:
                            root_ipos = o_el.attrib["xyz"]
                        if i_el is not None:
                            root_diag = f"{i_el.attrib.get('ixx', '0.02')} {i_el.attrib.get('iyy', '0.04')} {i_el.attrib.get('izz', '0.05')}"
                        break
            ET.SubElement(free_body, "inertial", {"pos": root_ipos, "mass": root_mass, "diaginertia": root_diag})
            for ch in children:
                free_body.append(ch)
        elif base_pos != (0.0, 0.0, 0.0):
            first_body = worldbody.find("body")
            if first_body is not None:
                first_body.set("pos", f"{base_pos[0]} {base_pos[1]} {base_pos[2]}")
        if add_ground:
            plane = ET.Element(
                "geom",
                {"name": "ground", "type": "plane", "size": "10 10 0.1", "rgba": "0.8 0.8 0.8 1"},
            )
            worldbody.insert(0, plane)

    if actuated_kp is not None:
        actuator_el = root.find("actuator")
        if actuator_el is None:
            actuator_el = ET.SubElement(root, "actuator")
        all_jnames = [mujoco.mj_id2name(base_model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(base_model.njnt)]
        targets = list(joint_names_filter) if joint_names_filter is not None else [n for n in all_jnames if n]
        for jn in targets:
            ET.SubElement(
                actuator_el,
                "position",
                {"name": f"pos_{jn}", "joint": jn, "kp": str(actuated_kp), "kv": str(actuated_kv)},
            )

    modified_xml = ET.tostring(root, encoding="unicode")
    m = mujoco.MjModel.from_xml_string(modified_xml, assets=assets or None)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d
