"""Knowledge-guided features: auxiliary predictions <target>_ing_pred and fortification flags.

    python -m nutpred.build_knowledge_guided_features --food-df food_df_features.csv \\
        --ingnut-df data/ingnut_df.example.csv --method opt \\
        --fortification-lexicon data/fortification_lexicon.example.csv --out-csv food_df_kg.csv

--method opt     constrained ingredient-ratio optimization
--method yf_opt  the same with predicted yield factors in the total-mass constraint
--method sum     unweighted sum of reference values of the retained ingredients
Products with no retained ingredient in the reference table get NaN.

--fortification-lexicon writes <nutrient>_fortified: a whole-word, case-insensitive match of any
listed term in the full ingredient statement. --rich-flags merges user-annotated high_<nutrient>
columns by fdc_id.
"""
from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path
from typing import List

import cvxpy as cp
import numpy as np
import pandas as pd

from nutpred import start_log
from nutpred.predict_yield_factors import YF_COL
from nutpred.prepare_food_df import NUT8, TARGETS, train_mask
from nutpred.preprocess_ingredients import INGREDIENT_CAP, map_ingredients, read_vocabulary

REPO = Path(__file__).resolve().parents[1]
AUX_SUFFIX = "_ing_pred"
REFERENCE_COLUMNS = {
    "Energy(kcal)": "Energy",
    "Carbohydrate(g)": "Carbohydrate, by difference",
    "Total fat(g)": "Total lipid (fat)",
    "Protein(g)": "Protein",
    "Sodium(mg)": "Sodium, Na",
    "Total sugar(g)": "Sugars, total",
    "Saturated fatty acids(g)": "Fatty acids, total saturated",
    "Cholesterol(mg)": "Cholesterol",
    "Calcium(mg)": "Calcium, Ca",
    "Fiber(g)": "Fiber, total dietary",
    "Iron(mg)": "Iron, Fe",
}
FORTIFICATION_NUTRIENTS = {"Calcium(mg)": "calcium", "Fiber(g)": "fiber", "Iron(mg)": "iron"}
MIN_RATIO = 1e-6
TOL = 1e-7
OSQP = dict(eps_abs=1e-9, eps_rel=1e-9, max_iter=100000, polish=True, verbose=False)


def residual_weights(references: np.ndarray, train_panels: np.ndarray) -> np.ndarray:
    """1/SD per nutrient over reference profiles and training panels, normalized to mean 1."""
    s = np.nanstd(np.vstack([references, train_panels]), axis=0, ddof=1)
    w = 1.0 / np.clip(s, 1e-9, None)
    w = np.clip(np.nan_to_num(w, nan=1.0, posinf=1e6, neginf=1e-6), 1e-6, 1e6)
    mu = np.mean(w)
    return w / (mu if np.isfinite(mu) and mu > 0 else 1.0)


def _yield_factors(tokens: List[str], cell, vocab_set: set) -> np.ndarray | None:
    values = ast.literal_eval(cell) if isinstance(cell, str) and cell.strip() else []
    out = []
    for i, tok in enumerate(tokens):
        if tok not in vocab_set:
            continue
        try:
            v = float(values[i]) if i < len(values) else 1.0
        except (TypeError, ValueError):
            v = 1.0
        out.append(float(np.clip(v, 1e-6, 1.0)) if np.isfinite(v) and v > 0 else 1.0)
    return np.asarray(out)


def fit_ratios(X: np.ndarray, y: np.ndarray, W: np.ndarray, yf: np.ndarray) -> np.ndarray | None:
    """min ||W (X a - y)||^2  s.t.  a_i >= eps, a_i >= a_{i+1}, sum(yf * a) <= 1."""
    k = X.shape[1]
    a = cp.Variable(k, pos=True)
    cons = [cp.sum(cp.multiply(a, yf)) <= 1]
    cons += [a[i] >= a[i + 1] for i in range(k - 1)]
    cons.append(a >= MIN_RATIO)
    prob = cp.Problem(cp.Minimize(cp.sum_squares((W @ X) @ a - W @ y)), cons)
    try:
        prob.solve(solver=cp.OSQP, **OSQP)
    except Exception:
        return None
    if prob.status not in ("optimal", "optimal_inaccurate") or a.value is None:
        return None
    w = np.asarray(a.value).reshape(-1)
    if (w.shape != (k,) or not np.isfinite(w).all() or (w < MIN_RATIO - TOL).any()
            or (np.diff(w) > TOL).any() or (w * yf).sum() > 1 + TOL):
        return None
    return w


def optimization_predictions(food_df, mapped, ingnut_df, vocab, use_yf: bool):
    index = {}
    for i, ing in enumerate(vocab):
        index.setdefault(ing, i)
    vocab_set = set(vocab)
    X_all = ingnut_df[[REFERENCE_COLUMNS[c] for c in NUT8]].to_numpy(float)
    Y = food_df[NUT8].to_numpy(float)
    W = np.diag(residual_weights(X_all, food_df.loc[train_mask(food_df), NUT8].to_numpy(float)))

    ratios = np.zeros((len(food_df), len(vocab)))
    n_failed = 0
    for j, tokens in enumerate(mapped):
        cols = [index[t] for t in tokens if t in vocab_set]
        if not cols:
            continue
        yf = np.ones(len(cols))
        if use_yf:
            yf_row = _yield_factors(tokens, food_df[YF_COL].iloc[j], vocab_set)
            if len(yf_row) == len(cols):
                yf = yf_row
        w = fit_ratios(X_all[cols].T, Y[j], W, yf)
        if w is None:
            n_failed += 1
            w = np.ones(len(cols)) / len(cols)
        np.add.at(ratios[j], cols, w)
    preds = {t: ratios @ ingnut_df[REFERENCE_COLUMNS[t]].to_numpy(float) for t in TARGETS}
    return preds, n_failed


def sum_predictions(mapped, ingnut_df, vocab):
    preds = {}
    for t in TARGETS:
        values = dict(zip(vocab, pd.to_numeric(ingnut_df[REFERENCE_COLUMNS[t]], errors="coerce")))
        out = np.full(len(mapped), np.nan)
        for j, tokens in enumerate(mapped):
            vals = [values.get(str(tok).strip().upper()) for tok in tokens]
            vals = [float(v) for v in vals if v is not None and np.isfinite(v)]
            if vals:
                out[j] = sum(vals)
        preds[t] = out
    return preds


def fortification_flags(ingredients: pd.Series, lexicon: pd.DataFrame) -> pd.DataFrame:
    text = ingredients.fillna("").astype(str).str.lower()
    out = {}
    for nutrient in FORTIFICATION_NUTRIENTS.values():
        terms = lexicon.loc[lexicon["nutrient"].str.lower() == nutrient, "term"].astype(str).str.lower().str.strip()
        if terms.empty:
            raise SystemExit(f"--fortification-lexicon has no terms for {nutrient!r}")
        pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, terms)) + r")\b")
        out[f"{nutrient}_fortified"] = text.map(lambda s: int(bool(pattern.search(s))))
    return pd.DataFrame(out, index=ingredients.index)


def add_ing_pred(df: pd.DataFrame, args, log) -> None:
    if args.method == "yf_opt" and YF_COL not in df.columns:
        raise SystemExit(f"--method yf_opt needs a {YF_COL!r} column; build it with nutpred.predict_yield_factors")
    ingnut_df, vocab = read_vocabulary(pd.read_csv(args.ingnut_df))
    _, mapped = map_ingredients(df, pd.read_excel(args.thesaurus_df),
                                cap=None if args.no_ingredient_cap else INGREDIENT_CAP)

    n_failed = 0
    if args.method == "sum":
        preds = sum_predictions(mapped, ingnut_df, vocab)
    else:
        preds, n_failed = optimization_predictions(df, mapped, ingnut_df, vocab, args.method == "yf_opt")
    vocab_set = set(vocab)
    covered = np.array([any(t in vocab_set for t in tokens) for tokens in mapped])
    for t, p in preds.items():
        df[f"{t}{AUX_SUFFIX}"] = np.where(covered, p, np.nan)

    log.info("method=%s: covered %s/%s products%s", args.method, f"{int(covered.sum()):,}", f"{len(df):,}",
             f"; failed solves (uniform ratios used): {n_failed}" if args.method != "sum" else "")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--food-df", type=Path, required=True)
    ap.add_argument("--out-csv", type=Path, required=True)
    ap.add_argument("--method", choices=["opt", "yf_opt", "sum"])
    ap.add_argument("--ingnut-df", type=Path, help="ingredient reference table (needed with --method)")
    ap.add_argument("--thesaurus-df", type=Path, default=REPO / "data/thesaurus.xlsx")
    ap.add_argument("--no-ingredient-cap", action="store_true",
                    help=f"map every ingredient instead of the first {INGREDIENT_CAP}")
    ap.add_argument("--fortification-lexicon", type=Path, help="CSV with columns nutrient (calcium, fiber, iron), term")
    ap.add_argument("--rich-flags", type=Path,
                    help="CSV with fdc_id and any of high_calcium, high_fiber, high_iron")
    args = ap.parse_args()
    if not (args.method or args.fortification_lexicon or args.rich_flags):
        ap.error("give --method, --fortification-lexicon and/or --rich-flags")
    if args.method and args.ingnut_df is None:
        ap.error("--method needs --ingnut-df")

    log = start_log(args.out_csv.parent, "build_knowledge_guided_features")
    log.info("Reading %s", args.food_df)
    df = pd.read_csv(args.food_df, low_memory=False)
    if args.fortification_lexicon:
        flags = fortification_flags(df["ingredients"], pd.read_csv(args.fortification_lexicon))
        df[flags.columns] = flags
        log.info("fortified: %s", ", ".join(f"{c} {int(flags[c].sum()):,}" for c in flags))
    if args.rich_flags:
        rich = pd.read_csv(args.rich_flags)
        cols = [f"high_{n}" for n in FORTIFICATION_NUTRIENTS.values() if f"high_{n}" in rich.columns]
        if not cols or rich["fdc_id"].duplicated().any():
            raise SystemExit("--rich-flags needs unique fdc_id and at least one high_<nutrient> column")
        df = df.drop(columns=[c for c in cols if c in df.columns]).merge(rich[["fdc_id"] + cols], on="fdc_id", how="left")
        log.info("rich flags merged: %s (%s products matched)", ", ".join(cols),
                 f"{int(df[cols[0]].notna().sum()):,}")
    if args.method:
        add_ing_pred(df, args, log)

    df.to_csv(args.out_csv, index=False)
    log.info("Wrote %s", args.out_csv)


if __name__ == "__main__":
    main()
