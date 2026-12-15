"""Download the public AI Energy Score v0 results into one flat CSV.

Source: https://huggingface.co/datasets/AIEnergyScore/results_v0 (public).
Each model directory holds a small results.json with measured total GPU energy
for one task, plus the model's parameter count and dtype.
"""
import csv
import json
import os
import sys
import urllib.request

API = "https://huggingface.co/api/datasets/AIEnergyScore/results_v0/tree/main?recursive=true"
RAW = "https://huggingface.co/datasets/AIEnergyScore/results_v0/resolve/main/{}"
OUT = os.path.join("results", "raw_measurements.csv")


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "wattscope/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def main():
    tree = get(API)
    paths = [t["path"] for t in tree if t["type"] == "file" and t["path"].endswith("results.json")]
    print(f"{len(paths)} result files", file=sys.stderr)
    rows = []
    for i, p in enumerate(paths, 1):
        try:
            d = get(RAW.format(p))
        except Exception as e:  # keep going; note the gap
            print(f"skip {p}: {e}", file=sys.stderr)
            continue
        cfg = d.get("config", {})
        for task, vals in (d.get("results") or {}).items():
            energy = vals.get("total_gpu_energy")
            if energy is None:
                continue
            rows.append(
                {
                    "model": cfg.get("model_name") or p.rsplit("/", 1)[0],
                    "task": task,
                    "total_gpu_energy_kwh": energy,
                    "params": cfg.get("params") or "",
                    "dtype": cfg.get("model_dtype") or "",
                }
            )
        if i % 25 == 0:
            print(f"  {i}/{len(paths)}", file=sys.stderr)
    rows.sort(key=lambda r: (r["task"], r["model"]))
    os.makedirs("results", exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "task", "total_gpu_energy_kwh", "params", "dtype"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
