"""Run the analysis over results/raw_measurements.csv and write results/summary.json."""
from __future__ import annotations

import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from wattscope import (  # noqa: E402
    Measurement,
    headroom,
    log_log_fit,
    matched_size_ratios,
    median,
    size_band,
)

RAW = os.path.join("results", "raw_measurements.csv")
OUT = os.path.join("results", "summary.json")
MIN_PER_TASK = 5


def load() -> list[Measurement]:
    with open(RAW, newline="", encoding="utf-8") as f:
        return [
            Measurement(
                model=r["model"],
                task=r["task"],
                energy_kwh=float(r["total_gpu_energy_kwh"]),
                params=int(r["params"]),
                dtype=r["dtype"],
            )
            for r in csv.DictReader(f)
            if r["params"] and float(r["total_gpu_energy_kwh"]) > 0
        ]


def main() -> None:
    rows = load()
    tasks: dict[str, list[Measurement]] = {}
    for r in rows:
        tasks.setdefault(r.task, []).append(r)

    fits = {}
    for task, members in sorted(tasks.items()):
        if len(members) < MIN_PER_TASK:
            continue
        fit = log_log_fit([m.params for m in members], [m.energy_kwh for m in members])
        fits[task] = {
            "slope": fit.slope,
            "intercept": fit.intercept,
            "r2": fit.r2,
            "n": fit.n,
            "spread_ratio": max(m.energy_kwh for m in members) / min(m.energy_kwh for m in members),
        }

    ratios = matched_size_ratios(rows)
    actual, swapped, saved = headroom(rows)

    # dtype comparison, restricted to size bands that hold both precisions
    by_band: dict[tuple[str, int], dict[str, list[float]]] = {}
    for r in rows:
        key = (r.task, size_band(r.params))
        by_band.setdefault(key, {}).setdefault(r.dtype, []).append(r.energy_kwh)
    dtype_pairs = []
    for (task, band), d in sorted(by_band.items()):
        if "float32" in d and "float16" in d:
            dtype_pairs.append(
                {
                    "task": task,
                    "band": band / 2,
                    "float32_median_kwh": median(d["float32"]),
                    "float16_median_kwh": median(d["float16"]),
                    "ratio": median(d["float32"]) / median(d["float16"]),
                }
            )

    summary = {
        "source": "AI Energy Score results_v0 (Hugging Face), public measured GPU energy",
        "n_measurements": len(rows),
        "n_models": len({r.model for r in rows}),
        "n_tasks": len(tasks),
        "fits": fits,
        "pooled_fit": {
            k: v
            for k, v in zip(
                ("slope", "intercept", "r2", "n"),
                (
                    lambda f: (f.slope, f.intercept, f.r2, f.n)
                )(log_log_fit([r.params for r in rows], [r.energy_kwh for r in rows])),
            )
        },
        "matched_size": {
            "n_bands": len(ratios),
            "median_ratio": median([v for _, v in ratios]) if ratios else None,
            "max_ratio": max([v for _, v in ratios]) if ratios else None,
            "bands": [{"band": k, "ratio": v} for k, v in ratios],
        },
        "headroom": {
            "actual_kwh": actual,
            "best_in_band_kwh": swapped,
            "fraction_saved": saved,
        },
        "dtype_pairs": dtype_pairs,
        "dtype_median_ratio": median([p["ratio"] for p in dtype_pairs]) if dtype_pairs else None,
        "rows": [
            {
                "model": r.model,
                "task": r.task,
                "energy_kwh": r.energy_kwh,
                "params": r.params,
                "dtype": r.dtype,
            }
            for r in rows
        ],
    }
    os.makedirs("results", exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"{len(rows)} measurements, {summary['n_models']} models, {len(tasks)} tasks")
    print(f"pooled exponent {summary['pooled_fit']['slope']:.2f}, R2 {summary['pooled_fit']['r2']:.2f}")
    for task, f in fits.items():
        print(f"  {task:22s} n={f['n']:3d} exponent={f['slope']:+.2f} R2={f['r2']:.2f} spread={f['spread_ratio']:.0f}x")
    print(f"matched-size bands: {len(ratios)}, median ratio {summary['matched_size']['median_ratio']:.1f}x, max {summary['matched_size']['max_ratio']:.0f}x")
    print(f"headroom: {saved * 100:.0f}% of GPU energy")
    if dtype_pairs:
        print(f"float32 vs float16 median ratio {summary['dtype_median_ratio']:.2f}x over {len(dtype_pairs)} bands")


if __name__ == "__main__":
    main()
