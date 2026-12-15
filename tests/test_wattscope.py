import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from wattscope import (  # noqa: E402
    Measurement,
    headroom,
    log_log_fit,
    matched_size_ratios,
    median,
    size_band,
)


def m(model, task, energy, params, dtype="float16"):
    return Measurement(model, task, energy, params, dtype)


def test_fit_recovers_a_known_power_law():
    xs = [1e6, 1e7, 1e8, 1e9]
    ys = [2.0 * x ** 0.5 for x in xs]
    fit = log_log_fit(xs, ys)
    assert fit.slope == pytest.approx(0.5, abs=1e-9)
    assert fit.r2 == pytest.approx(1.0, abs=1e-9)
    assert fit.intercept == pytest.approx(math.log10(2.0), abs=1e-9)
    assert fit.n == 4


def test_fit_needs_enough_points():
    with pytest.raises(ValueError):
        log_log_fit([1.0, 2.0], [1.0, 2.0])


def test_fit_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        log_log_fit([1.0, 2.0, 3.0], [1.0, 2.0])


def test_size_band_groups_within_a_half_decade():
    assert size_band(1_000_000) == size_band(2_000_000)
    assert size_band(1_000_000) != size_band(10_000_000)
    with pytest.raises(ValueError):
        size_band(0)


def test_matched_size_ratio_is_worst_over_best():
    rows = [
        m("a", "t", 1.0, 1_000_000),
        m("b", "t", 4.0, 2_000_000),
        m("c", "t", 9.0, 1_000_000_000),  # alone in its band, so ignored
    ]
    ratios = dict(matched_size_ratios(rows))
    assert len(ratios) == 1
    assert list(ratios.values())[0] == pytest.approx(4.0)


def test_headroom_counts_only_within_band_swaps():
    rows = [
        m("a", "t", 1.0, 1_000_000),
        m("b", "t", 3.0, 1_500_000),
        m("c", "t", 5.0, 1_000_000_000),
    ]
    actual, swapped, saved = headroom(rows)
    assert actual == pytest.approx(9.0)
    assert swapped == pytest.approx(1.0 + 1.0 + 5.0)
    assert saved == pytest.approx(2.0 / 9.0)


def test_headroom_is_zero_when_every_model_is_already_best():
    rows = [m("a", "t", 2.0, 1_000_000), m("b", "u", 3.0, 1_000_000_000)]
    _, _, saved = headroom(rows)
    assert saved == pytest.approx(0.0)


def test_median_handles_both_parities():
    assert median([3.0, 1.0, 2.0]) == 2.0
    assert median([4.0, 1.0, 3.0, 2.0]) == 2.5
    with pytest.raises(ValueError):
        median([])
