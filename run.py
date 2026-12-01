#!/usr/bin/env python3
"""Train and evaluate the prediction models on a feature table; write metrics, predictions and plots.

    python run.py --hurdle --ing-feature "binary+score+umap_20" --n-trials 100 --shap
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from nutpred.build_knowledge_guided_features import FORTIFICATION_NUTRIENTS
from nutpred.embed import expand_vector_column
from nutpred.predict import MODEL_TYPES, train_and_evaluate
from nutpred.prepare_food_df import NUT3, NUT8, SPLIT_COL, TARGETS, TEST, assign_split
from nutpred.viz import plot_observed_vs_predicted, plot_shap, plot_target_distributions

PANELS = {"nut8": NUT8, "nut3": NUT3}
EXTRA_GROUPS = {
    "fortifier": lambda df, t: [f"{FORTIFICATION_NUTRIENTS[t]}_fortified"]
    + [c for c in [f"high_{FORTIFICATION_NUTRIENTS[t]}"] if c in df.columns],
    "ing_pred": lambda df, t: [f"{t}_ing_pred"],
}
logger = logging.getLogger("nutpred")


def ingredient_columns(df: pd.DataFrame, group: str) -> list:
    if group in ("binary", "score"):
        cols = [c for c in df.columns if c.startswith(f"{group}_")]
    elif re.fullmatch(r"umap_\d+", group):
        if group not in df.columns and not any(c.startswith(f"{group}_") for c in df.columns):
            raise SystemExit(f"--ing-feature {group}: no {group} column in --food-df")
        if not any(re.fullmatch(rf"{group}_\d+", c) for c in df.columns):
            expanded = expand_vector_column(df, group)
            df[expanded.columns] = expanded
        cols = [c for c in df.columns if re.fullmatch(rf"{group}_\d+", c)]
    else:
        raise SystemExit(f"unknown ingredient feature {group!r}; use binary, score or umap_<d>")
    if not cols:
        raise SystemExit(f"--ing-feature {group}: no {group}_ columns in --food-df")
    return cols


def build_feature_sets(df, base_panel, ing_features, extra_groups, targets) -> dict:
    """{name: {target: columns}}; extra groups add only the modelled target's columns."""
    sets = {}
    for token in ing_features:
        groups = [] if token == "none" else token.split("+")
        cols = list(PANELS[base_panel]) + [c for g in groups for c in ingredient_columns(df, g)]
        name = "+".join([base_panel] + groups + extra_groups)
        sets[name] = {}
        for target in targets:
            extra = [c for g in extra_groups for c in EXTRA_GROUPS[g](df, target)]
            missing = [c for c in extra if c not in df.columns]
            if missing:
                raise SystemExit(f"--extra-feature-groups: columns not in --food-df: {missing}")
            sets[name][target] = cols + extra
    return sets


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--food-df", type=Path, default=REPO / "data/food_df.example.csv")
    ap.add_argument("--outdir", type=Path, default=Path("nutpred_outputs"))
    ap.add_argument("--base-panel", choices=list(PANELS), default="nut8")
    ap.add_argument("--ing-feature", default="none,binary,score,umap_20",
                    help="comma-separated feature sets added to the base panel; '+' combines groups "
                         "(binary, score, umap_<d>), 'none' is the base panel alone (default: %(default)s)")
    ap.add_argument("--extra-feature-groups", default="",
                    help="comma-separated: fortifier (<nutrient>_fortified, plus high_<nutrient> if present), "
                         "ing_pred (<target>_ing_pred); each model gets its own target's columns")
    ap.add_argument("--covered-only", action="store_true",
                    help="after the split, keep only products with knowledge-guided predictions")
    ap.add_argument("--hurdle", action="store_true", help="zero classifier + positive-value regressor")
    ap.add_argument("--model-type", choices=MODEL_TYPES, default="xgboost")
    ap.add_argument("--n-trials", type=int, default=100, help="Optuna trials per tuned model")
    ap.add_argument("--n-jobs", type=int, default=1, help="threads per model fit")
    ap.add_argument("--targets", nargs="+", choices=TARGETS, default=TARGETS)
    ap.add_argument("--random-state", type=int, default=42)
    ap.add_argument("--shap", action="store_true", help="SHAP plots (XGBoost only)")
    args = ap.parse_args()
    if args.shap and args.model_type != "xgboost":
        ap.error("--shap needs --model-type xgboost")

    args.outdir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(args.outdir / "run.log"), logging.StreamHandler()])
    (args.outdir / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))

    df = pd.read_csv(args.food_df, low_memory=False)
    df[SPLIT_COL] = assign_split(df, seed=args.random_state).to_numpy()
    if args.covered_only:
        aux = [f"{t}_ing_pred" for t in TARGETS]
        if any(c not in df.columns for c in aux):
            raise SystemExit("--covered-only needs the <target>_ing_pred columns from build_knowledge_guided_features")
        df = df[df[aux].notna().all(axis=1)].reset_index(drop=True)
    extra_groups = [g for g in args.extra_feature_groups.split(",") if g]
    unknown = [g for g in extra_groups if g not in EXTRA_GROUPS]
    if unknown:
        ap.error(f"unknown --extra-feature-groups {unknown}; choose from {list(EXTRA_GROUPS)}")
    feature_sets = build_feature_sets(df, args.base_panel, args.ing_feature.split(","), extra_groups, args.targets)
    split = df[SPLIT_COL].value_counts()
    logger.info("%d products: %d train / %d test", len(df), split.get("train", 0), split.get("test", 0))

    metrics, preds, models = train_and_evaluate(df, feature_sets, args.targets, args.model_type, args.hurdle,
                                                args.n_trials, args.n_jobs, args.random_state)
    metrics.to_csv(args.outdir / "metrics.csv", index=False)
    id_cols = [c for c in ["fdc_id", "description", SPLIT_COL, "n_ingredients", "serving_size",
                           "serving_size_unit"] + args.targets if c in df.columns]
    df = pd.concat([df, preds], axis=1)
    df[id_cols + list(preds.columns)].to_csv(args.outdir / "predictions.csv", index=False)

    if args.targets == TARGETS:
        test = df[SPLIT_COL].eq(TEST).to_numpy()
        plot_target_distributions(df, args.outdir / "target_distributions.png")
        for name in feature_sets:
            plot_observed_vs_predicted(df, test, name, args.outdir / f"observed_vs_predicted_{name}.png")
            if args.shap:
                plot_shap(models, df, test, name, args.base_panel, PANELS[args.base_panel],
                          args.outdir / f"shap_{name}.png")
    logger.info("Wrote %s", args.outdir)
    print(metrics.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
