"""Pure helpers for the energy analysis. No I/O, so they are easy to test."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Measurement:
    model: str
    task: str
    energy_kwh: float   # measured GPU energy for the task's fixed query batch
    params: int
    dtype: str


@dataclass(frozen=True)
class Fit:
    slope: float        # exponent b in energy ~ params**b
    intercept: float
    r2: float
    n: int


def log_log_fit(xs: list[float], ys: list[float]) -> Fit:
    """Least-squares fit of log10(y) = intercept + slope * log10(x)."""
    if len(xs) != len(ys):
        raise ValueError("xs and ys must be the same length")
    if len(xs) < 3:
        raise ValueError("need at least 3 points")
    lx = [math.log10(x) for x in xs]
    ly = [math.log10(y) for y in ys]
    n = len(lx)
    mx = sum(lx) / n
    my = sum(ly) / n
    sxx = sum((v - mx) ** 2 for v in lx)
    sxy = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
    if sxx == 0:
        raise ValueError("no spread in x")
    slope = sxy / sxx
    intercept = my - slope * mx
    ss_res = sum((b - (intercept + slope * a)) ** 2 for a, b in zip(lx, ly))
    ss_tot = sum((b - my) ** 2 for b in ly)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return Fit(slope=slope, intercept=intercept, r2=r2, n=n)


def size_band(params: int, per_decade: int = 2) -> int:
    """Bucket a parameter count into half-decade bands (a factor of ~3.2 wide)."""
    if params <= 0:
        raise ValueError("params must be positive")
    return math.floor(math.log10(params) * per_decade)


def matched_size_ratios(rows: list[Measurement], per_decade: int = 2) -> list[tuple[str, float]]:
    """Worst/best measured energy ratio inside each (task, size band) with >= 2 models."""
    groups: dict[tuple[str, int], list[Measurement]] = {}
    for r in rows:
        groups.setdefault((r.task, size_band(r.params, per_decade)), []).append(r)
    out = []
    for (task, band), members in sorted(groups.items()):
        if len(members) < 2:
            continue
        lo = min(m.energy_kwh for m in members)
        hi = max(m.energy_kwh for m in members)
        if lo > 0:
            out.append((f"{task} | band 10^{band / per_decade:.1f}", hi / lo))
    return out


def headroom(rows: list[Measurement], per_decade: int = 2) -> tuple[float, float, float]:
    """Energy for one query batch per model, before and after swapping each model
    for the lowest-energy model in its own task and size band.

    Returns (actual_kwh, best_in_band_kwh, fraction_saved).
    """
    best: dict[tuple[str, int], float] = {}
    for r in rows:
        key = (r.task, size_band(r.params, per_decade))
        if key not in best or r.energy_kwh < best[key]:
            best[key] = r.energy_kwh
    actual = sum(r.energy_kwh for r in rows)
    swapped = sum(best[(r.task, size_band(r.params, per_decade))] for r in rows)
    if actual == 0:
        return 0.0, 0.0, 0.0
    return actual, swapped, (actual - swapped) / actual


def median(values: list[float]) -> float:
    if not values:
        raise ValueError("no values")
    s = sorted(values)
    mid = len(s) // 2
    if len(s) % 2:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2
