import numpy as np
import pytest

from nutpred.metrics import declared_value, eu_bounds, eu_mask, select_threshold, w20_mask, w20z_mask

GRAMS = np.array(["g"] * 3, dtype=object)


def test_w20_needs_an_exact_zero_for_a_declared_zero():
    assert w20_mask([100, 100, 0, 0], [119, 121, 0, 0.1]).tolist() == [True, False, True, False]


def test_w20z_forgives_amounts_below_the_zero_threshold_strictly():
    y = np.array([0.0, 50.0, 90.0])
    p = np.array([80.0, 80.0, 90.0])
    serving = np.array([30.0, 30.0, 28.9])
    assert w20z_mask(y, p, "Calcium(mg)", serving, GRAMS).tolist() == [True, True, True]
    assert w20z_mask(y, p, "Calcium(mg)", serving, np.array(["oz"] * 3)).tolist() == [False, False, True]
    at_threshold = w20z_mask([0.0], [26.0 / 30 * 100], "Calcium(mg)", [30.0], ["g"])
    assert not at_threshold[0]


def test_declared_value_rounding():
    assert declared_value([0.5, 0.55, 9.96, 12.4], "Fiber(g)").tolist() == [0.0, 0.6, 10.0, 12.0]
    assert declared_value([123.45, 0.0], "Calcium(mg)").tolist() == [123.0, 0.0]
    assert declared_value([1.25], "Iron(mg)").tolist() == [1.3]


def test_eu_tolerance_applies_to_the_rounding_interval_and_rounds_the_bounds():
    assert [b.tolist() for b in eu_bounds([8.5], "Fiber(g)")] == [[6.5], [11.0]]
    assert eu_mask([10.8, 11.1, 6.5, 6.4], [8.5] * 4, "Fiber(g)").tolist() == [True, False, True, False]
    assert eu_mask([146.0, 147.0, 65.0, 64.9], [100.0] * 4, "Calcium(mg)").tolist() == [True, False, True, False]
    assert eu_mask([5.0, 5.1, 0.0, 2.5, 2.6], [3.0, 3.0, 0.4, 0.4, 0.4], "Fiber(g)").tolist() == [True, False, True, True, False]


def test_f1_threshold_is_chosen_from_the_given_rows():
    y = np.array([0, 0, 1, 1])
    assert select_threshold(y, np.array([0.1, 0.2, 0.7, 0.8])) == pytest.approx(0.21)
