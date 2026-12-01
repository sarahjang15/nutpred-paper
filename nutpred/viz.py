"""Plots: target distributions, SHAP attribution, observed vs predicted with tolerances."""
from __future__ import annotations

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from nutpred.metrics import MASS_UNITS, ZERO_PER_SERVING, eu_mask, w20_mask, w20z_mask, zero_allowance_mask
from nutpred.prepare_food_df import TARGETS

GREEN, ORANGE, GREY, EU_LINE = "#1b9e77", "#ff7f0e", "#c4c8d0", "#0b5d3b"
BLOCK_COLORS = ["#2878d6", "#e8683a", "#1aae78", "#eea300", "#8e6cc9", "#7a7a7a"]
FIG3_ORDER = ["Calcium(mg)", "Iron(mg)", "Fiber(g)"]


def _unit(target: str) -> str:
    return re.search(r"\((\w+)\)", target).group(1)


def plot_target_distributions(df: pd.DataFrame, path) -> None:
    """Distributions of the three targets."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, target in zip(axes, TARGETS):
        ax.hist(pd.to_numeric(df[target], errors="coerce").dropna(), bins=100, color="#4c72b0")
        ax.set_title(f"{target} distribution (N={len(df):,})", fontsize=14)
        ax.set_xlabel(target, fontsize=12)
        ax.set_ylabel("Count", fontsize=12)
        ax.grid(alpha=0.4, linestyle=":")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def feature_block(col: str, base_panel: str, panel_cols) -> str:
    if col in panel_cols:
        return base_panel
    m = re.match(r"umap_(\d+)_\d+$", col)
    if m:
        return f"emb_d{m.group(1)}"
    if col.startswith(("binary_", "score_")):
        return col.split("_", 1)[0]
    if col.endswith("_ing_pred"):
        return "ing_pred"
    return "fortification"


def _feature_label(col: str) -> str:
    m = re.match(r"umap_(\d+)_(\d+)$", col)
    if m:
        return f"emb_d{m.group(1)} dim {m.group(2)}"
    if col.startswith(("binary_", "score_")):
        kind, ing = col.split("_", 1)
        return f"{kind}: {ing.lower()}"
    return col


def plot_shap(models: dict, df: pd.DataFrame, test: np.ndarray, feature_set: str,
            base_panel: str, panel_cols, path, top_n: int = 8) -> None:
    """Stage 2 (or single-stage) regressor TreeSHAP on test rows: block shares and top features."""
    import shap

    shap_by_target = {}
    for target in TARGETS:
        m = models[(feature_set, target)]
        X = m["X"][test]
        sv = np.asarray(shap.TreeExplainer(m["regressor"]).shap_values(X))
        shap_by_target[target] = (sv, X, m["features"])

    cols0 = shap_by_target[TARGETS[0]][2]
    blocks = list(dict.fromkeys(feature_block(c, base_panel, panel_cols) for c in cols0))
    colors = dict(zip(blocks, BLOCK_COLORS))

    fig = plt.figure(figsize=(12, 15))
    gs = GridSpec(4, 3, figure=fig, height_ratios=[1.0, 1.3, 1.3, 1.3], width_ratios=[1, 1.6, 0.05],
                  hspace=0.45, wspace=0.15)
    ax = fig.add_subplot(gs[0, :2])
    for i, target in enumerate(TARGETS):
        sv, _, cols = shap_by_target[target]
        share = pd.Series(np.abs(sv).mean(axis=0), index=[feature_block(c, base_panel, panel_cols) for c in cols])
        share = share.groupby(level=0).sum()
        share = 100 * share / share.sum() if share.sum() > 0 else share
        left = 0.0
        for b in blocks:
            v = float(share.get(b, 0.0))
            ax.barh(i, v, left=left, color=colors[b], edgecolor="white")
            if v >= 4:
                ax.text(left + v / 2, i, f"{v:.1f}", ha="center", va="center", color="white", fontsize=11)
            left += v
    ax.set_yticks(range(len(TARGETS)), [t.split("(")[0] for t in TARGETS], fontsize=13)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of total mean |TreeSHAP| (%)", fontsize=12)
    counts = pd.Series([feature_block(c, base_panel, panel_cols) for c in cols0]).value_counts()
    ax.legend(handles=[Patch(color=colors[b], label=f"{b} ({counts[b]})") for b in blocks],
              loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=len(blocks), frameon=False, fontsize=11)
    ax.text(-0.25, 1.15, "a", transform=ax.transAxes, fontweight="bold", fontsize=16)

    for i, target in enumerate(TARGETS):
        sv, X, cols = shap_by_target[target]
        mean_abs = np.abs(sv).mean(axis=0)
        top = np.argsort(mean_abs)[::-1][:top_n]
        ax_bar = fig.add_subplot(gs[i + 1, 0])
        ax_bee = fig.add_subplot(gs[i + 1, 1], sharey=ax_bar)
        ypos = np.arange(len(top))
        ax_bar.barh(ypos, mean_abs[top],
                    color=[colors[feature_block(cols[k], base_panel, panel_cols)] for k in top])
        ax_bar.set_yticks(ypos, [_feature_label(cols[k]) for k in top], fontsize=11)
        ax_bar.invert_xaxis()
        ax_bar.invert_yaxis()
        ax_bar.set_xlabel("mean |SHAP|", fontsize=11)
        ax_bar.set_title(target.replace("(", " ("), loc="left", fontsize=13, x=-0.6)
        if i == 0:
            ax_bar.text(-0.6, 1.25, "b", transform=ax_bar.transAxes, fontweight="bold", fontsize=16)
        rng = np.random.default_rng(0)
        for r, k in enumerate(top):
            lo, hi = np.nanpercentile(X[:, k], [5, 95])
            scaled = np.clip((X[:, k] - lo) / (hi - lo), 0, 1) if hi > lo else np.full(len(X), 0.5)
            sc = ax_bee.scatter(sv[:, k], r + rng.uniform(-0.3, 0.3, len(X)), c=scaled, cmap="Blues",
                                vmin=-0.3, vmax=1, s=3, linewidths=0)
        ax_bee.axvline(0, color="#999999", linewidth=0.8)
        ax_bee.tick_params(labelleft=False)
        ax_bee.set_xlabel(f"SHAP value (impact on predicted {target.split('(')[0].lower()})", fontsize=11)
    cbar = fig.colorbar(sc, cax=fig.add_subplot(gs[1:, 2]), ticks=[-0.3, 1])
    cbar.ax.set_yticklabels(["low", "high"])
    cbar.set_label("Feature value")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _eu_limits(target: str, x_max: float, y_max: float, n: int = 400):
    x = np.linspace(0, x_max, n)
    p = np.linspace(0, y_max * 1.5, 3000)
    lower, upper = np.full(n, np.nan), np.full(n, np.nan)
    for i, xi in enumerate(x):
        ok = eu_mask(np.full(len(p), xi), p, target)
        if ok.any():
            lower[i], upper[i] = p[ok].min(), p[ok].max()
    return x, lower, upper


def _panel(ax, x, y, colors, lim, unit, threshold=None, eu=None):
    ax.scatter(x, y, c=colors, s=6, alpha=0.6, linewidths=0)
    grid = np.array([0, lim])
    ax.plot(grid, grid, color="#999999", linewidth=0.7)
    ax.plot(grid, 1.2 * grid, "k--", linewidth=1.5)
    ax.plot(grid, 0.8 * grid, "k--", linewidth=1.5)
    if threshold is not None:
        ax.add_patch(plt.Rectangle((0, 0), threshold, threshold, color=ORANGE, alpha=0.15))
    if eu is not None:
        ex, lo, hi = eu
        ax.plot(ex, lo, color=EU_LINE, linewidth=2)
        ax.plot(ex, hi, color=EU_LINE, linewidth=2)
    ax.set_xlim(-lim * 0.02, lim)
    ax.set_ylim(-lim * 0.02, lim)
    ax.set_xlabel(f"y_true ({unit})", fontsize=11)
    ax.set_ylabel(f"y_pred ({unit})", fontsize=11)
    ax.grid(alpha=0.3)


def plot_observed_vs_predicted(df: pd.DataFrame, test: np.ndarray, feature_set: str, path) -> None:
    """Observed vs predicted per serving (full and near zero) and per 100 g, with W20 / W20-Z / EU."""
    t = df[test]
    serving = pd.to_numeric(t["serving_size"], errors="coerce").to_numpy(float)
    unit_ok = t["serving_size_unit"].astype(str).str.strip().str.lower().isin(MASS_UNITS).to_numpy()
    fig, axes = plt.subplots(3, 3, figsize=(17, 15))
    for c, target in enumerate(FIG3_ORDER):
        y = t[target].to_numpy(float)
        p = t[f"{target}_pred_{feature_set}"].to_numpy(float)
        eu = eu_mask(y, p, target)
        allow = zero_allowance_mask(y, p, target, t["serving_size"], t["serving_size_unit"])
        colors = np.where(eu, GREEN, np.where(allow, ORANGE, GREY))
        w20 = w20_mask(y, p).mean()
        w20z = w20z_mask(y, p, target, t["serving_size"], t["serving_size_unit"]).mean()
        u, thr = _unit(target), ZERO_PER_SERVING[target]

        ok = unit_ok & np.isfinite(serving)
        ys, ps = y[ok] * serving[ok] / 100, p[ok] * serving[ok] / 100
        lim = float(np.nanpercentile(ys, 99.5))
        _panel(axes[0, c], ys, ps, colors[ok], lim, f"{u} per serving", threshold=thr)
        axes[0, c].set_title(f"{target}\nW20 {w20:.1%}    W20-Z {w20z:.1%}    EU {eu.mean():.1%}\n"
                             f"per serving  (0 – {lim:.3g} {u}/serving)", fontsize=13)
        _panel(axes[1, c], ys, ps, colors[ok], 3 * thr, f"{u} per serving", threshold=thr)
        axes[1, c].set_title(f"near zero  (0 – {3 * thr:.3g} {u}/serving; zero threshold {thr:g})", fontsize=12)

        lim100 = float(np.nanpercentile(y, 99.5))
        _panel(axes[2, c], y, p, colors, lim100, f"{u}/100 g", eu=_eu_limits(target, lim100, lim100))
        axes[2, c].set_title(f"per 100 g  (0 – {lim100:.3g} {u}/100 g)", fontsize=12)

    handles = [Line2D([], [], color="k", linestyle="--", label="W20  ±20%"),
               Line2D([], [], color=EU_LINE, label="EU"),
               Patch(color=ORANGE, alpha=0.2, label="zero threshold"),
               Line2D([], [], marker="o", color=GREEN, linestyle="", label="within EU tolerance"),
               Line2D([], [], marker="o", color=ORANGE, linestyle="", label="zero threshold only"),
               Line2D([], [], marker="o", color=GREY, linestyle="", label="outside both")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=200)
    plt.close(fig)
