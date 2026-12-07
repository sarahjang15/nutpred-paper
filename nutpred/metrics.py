"""Evaluation metrics: R², RMSE, W20, W20-Z, EU tolerance, and Stage 1 classifier metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score, roc_auc_score

# 21 CFR 101.9(c): per-serving amounts below which a label may declare zero.
ZERO_PER_SERVING = {"Calcium(mg)": 26.0, "Fiber(g)": 0.5, "Iron(mg)": 0.36}
MASS_UNITS = {"g", "grm", "gm", "ml", "mlt"}

# EU Guidance (2012) Table 4 rounding and Table 1 tolerance.
SIGFIG = {"Calcium(mg)": 3, "Iron(mg)": 2}
MACRO_ROUNDING = ((10.0, 1.0, True), (0.5, 0.1, False))
MINERAL_BAND = (-0.35, 0.45)
FIBER_BAND = ((10.0, 2.0), (40.0, 0.20), 8.0)

F1_THRESHOLDS = np.linspace(0.01, 0.99, 99)


def w20_mask(y, p) -> np.ndarray:
    """Within ±20 %; a declared zero needs a zero prediction."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    zero = y == 0
    hit = np.empty(len(y), dtype=bool)
    hit[zero] = np.abs(p[zero]) <= 1e-8
    with np.errstate(divide="ignore", invalid="ignore"):
        hit[~zero] = np.abs(p[~zero] - y[~zero]) / y[~zero] <= 0.20
    return hit


def zero_allowance_mask(y, p, target, serving_size, serving_size_unit) -> np.ndarray:
    """Observed and predicted per-serving amounts both below the zero-declaration threshold."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    unit = pd.Series(serving_size_unit).astype(str).str.strip().str.lower().to_numpy()
    serving = pd.to_numeric(pd.Series(serving_size), errors="coerce").to_numpy(float)
    obs, pred = np.abs(y) * serving / 100.0, np.abs(p) * serving / 100.0
    thr = ZERO_PER_SERVING[target]
    return (np.isin(unit, list(MASS_UNITS)) & np.isfinite(obs) & np.isfinite(pred)
            & (obs < thr) & (pred < thr))


def w20z_mask(y, p, target, serving_size, serving_size_unit) -> np.ndarray:
    return w20_mask(y, p) | zero_allowance_mask(y, p, target, serving_size, serving_size_unit)


def _scale_back(counts, decimals):
    """counts * 10**-decimals, dividing for fractional steps so the result is the nearest double."""
    d = np.asarray(decimals)
    pos = d > 0
    return np.where(pos, counts / np.power(10.0, np.where(pos, d, 0)),
                    counts * np.power(10.0, np.where(pos, 0, -d)))


def _round_step(values, step):
    counts = np.floor(np.abs(values) / step + 0.5 + 1e-9)
    return np.sign(values) * _scale_back(counts, int(round(-np.log10(step))))


def _round_sigfig(values, digits):
    out = np.zeros_like(values)
    nz = np.isfinite(values) & (values != 0)
    decimals = (digits - 1 - np.floor(np.log10(np.abs(values[nz])))).astype(int)
    counts = np.floor(np.abs(values[nz]) * np.power(10.0, decimals) + 0.5 + 1e-9)
    out[nz] = np.sign(values[nz]) * _scale_back(counts, decimals)
    out[~np.isfinite(values)] = np.nan
    return out


def declared_value(p, target) -> np.ndarray:
    """A prediction rounded as it would be printed on a label (halves away from zero)."""
    v = np.asarray(p, float)
    finite = np.isfinite(v)
    v = np.where(finite, np.maximum(v, 0.0), np.nan)
    if target in SIGFIG:
        return _round_sigfig(v, SIGFIG[target])
    out = np.zeros_like(v)
    remaining = finite.copy()
    mag = np.where(finite, np.abs(v), 0.0)
    for bound, step, inclusive in MACRO_ROUNDING:
        sel = remaining & (mag >= bound if inclusive else mag > bound)
        out[sel] = _round_step(v[sel], step)
        remaining &= ~sel
    out[~finite] = np.nan
    return out


def _rounding_step(values, target) -> np.ndarray:
    v = np.abs(np.asarray(values, float))
    out = np.full(v.shape, np.nan)
    live = np.isfinite(v) & (v > 0)
    if target in SIGFIG:
        out[live] = np.power(10.0, np.floor(np.log10(v[live])) - (SIGFIG[target] - 1))
        return out
    remaining = live.copy()
    for bound, step, inclusive in MACRO_ROUNDING:
        sel = remaining & (v >= bound if inclusive else v > bound)
        out[sel] = step
        remaining &= ~sel
    return out


def _rounding_interval(d, target) -> tuple[np.ndarray, np.ndarray]:
    d = np.asarray(d, float)
    lo, hi = np.full(d.shape, np.nan), np.full(d.shape, np.nan)
    floor = None if target in SIGFIG else MACRO_ROUNDING[-1][0]
    zero = np.isfinite(d) & (d == 0)
    lo[zero] = 0.0
    hi[zero] = 0.0 if floor is None else floor
    pos = np.isfinite(d) & (d > 0)
    if pos.any():
        dp = d[pos]
        step_hi = _rounding_step(dp, target)
        step_lo = _rounding_step(dp * (1.0 - 1e-12), target)
        on_floor = ~np.isfinite(step_hi)
        if on_floor.any():
            step_hi[on_floor] = _rounding_step(dp[on_floor] * (1.0 + 1e-12), target)
            step_lo[on_floor] = step_hi[on_floor]
        lo[pos] = dp - step_lo / 2.0
        hi[pos] = dp + step_hi / 2.0 - step_hi / 10.0
        if floor is not None:
            lo[pos] = np.maximum(lo[pos], floor)
    return lo, hi


def _fiber_halfwidth(values) -> np.ndarray:
    (low, low_abs), (high, rel), high_abs = FIBER_BAND
    v = np.abs(np.asarray(values, float))
    return np.where(v < low, low_abs, np.where(v <= high, rel * v, high_abs))


def eu_bounds(p, target) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = _rounding_interval(declared_value(p, target), target)
    if target in SIGFIG:
        lower, upper = lo * (1.0 + MINERAL_BAND[0]), hi * (1.0 + MINERAL_BAND[1])
    else:
        lower, upper = lo - _fiber_halfwidth(lo), hi + _fiber_halfwidth(hi)
    return declared_value(lower, target), declared_value(upper, target)


def eu_mask(y, p, target) -> np.ndarray:
    y = np.asarray(y, float)
    lower, upper = eu_bounds(p, target)
    ok = np.isfinite(y) & np.isfinite(lower) & np.isfinite(upper)
    out = np.zeros(len(y), dtype=bool)
    out[ok] = (y[ok] >= lower[ok]) & (y[ok] <= upper[ok])
    return out


def regression_metrics(y, p, target, serving_size, serving_size_unit) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {
        "R2": float(r2_score(y, p)),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "W20": float(w20_mask(y, p).mean()),
        "W20_Z": float(w20z_mask(y, p, target, serving_size, serving_size_unit).mean()),
        "EU": float(eu_mask(y, p, target).mean()),
    }


def select_threshold(y_zero, prob_zero) -> float:
    """Cut-off on the zero-class probability that maximises F1 (first best on 0.01..0.99)."""
    best_thr, best = 0.5, -np.inf
    for thr in F1_THRESHOLDS:
        score = f1_score(y_zero, (prob_zero >= thr).astype(int), zero_division=0)
        if score > best:
            best, best_thr = float(score), float(thr)
    return best_thr


def classifier_metrics(y_zero, z_pred, prob_zero) -> dict:
    two_classes = len(np.unique(y_zero)) == 2
    return {
        "Stage1_Accuracy": float(accuracy_score(y_zero, z_pred)),
        "Stage1_F1": float(f1_score(y_zero, z_pred, zero_division=0)) if two_classes else np.nan,
        "Stage1_AUROC": float(roc_auc_score(y_zero, prob_zero)) if two_classes else np.nan,
    }
