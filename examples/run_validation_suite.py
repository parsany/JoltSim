#!/usr/bin/env python3
"""Run all 5 cross-engine validation & Pareto benchmark experiments and export CSV + SVG reports."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

from validation_common import RESULTS_DIR, env_metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Run JoltSim 5-part validation suite")
    parser.add_argument("--quick", action="store_true", help="Run compact CI-friendly sweeps")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR, help="Output folder for CSV and SVG files")
    args = parser.parse_args()

    meta = env_metadata()
    print(f"=== JoltSim Validation Suite ({meta['cpu']}, {meta['threads']} threads) ===")
    print(f"Versions: JoltSim={meta['joltsim_version']}, MuJoCo={meta['mujoco_version']}, PyBullet={meta['pybullet_version']}\n")

    modules = [
        "01_panda_validation",
        "02_a1_validation",
        "03_contacts_and_energy",
        "04_clutter_666_pareto",
        "05_lidar_validation",
    ]
    outputs = []
    for mod_name in modules:
        mod = importlib.import_module(mod_name)
        res = mod.run_experiment(quick=args.quick, out_dir=args.out_dir)
        outputs.append((mod_name, res.get("csv"), res.get("svg")))
        print()

    print("=== Generated Reports ===")
    for name, csv_p, svg_p in outputs:
        print(f"  {name:24s} -> CSV: {csv_p} | SVG: {svg_p}")


if __name__ == "__main__":
    main()
