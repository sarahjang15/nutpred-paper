"""Prepare a cohort table: validity check, outlier removal, duplicate removal.

    python -m nutpred.prepare_food_df --food-df cohort.csv --out-csv food_df.csv

The train/test split used by every later step is defined here as well.
"""
from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

NUT8 = [
    "Energy(kcal)", "Carbohydrate(g)", "Total fat(g)", "Protein(g)",
    "Sodium(mg)", "Total sugar(g)", "Saturated fatty acids(g)", "Cholesterol(mg)",
]
NUT3 = ["Carbohydrate(g)", "Total fat(g)", "Protein(g)"]
TARGETS = ["Calcium(mg)", "Fiber(g)", "Iron(mg)"]

VALIDITY_NUTRIENTS = [
    "Energy(kcal)", "Carbohydrate(g)", "Total fat(g)", "Protein(g)",
    "Saturated fatty acids(g)", "Cholesterol(mg)",
]
# Fat components and the divisor that puts each in grams.
FAT_COMPONENTS = {"Trans fatty acids(g)": 1, "Saturated fatty acids(g)": 1, "Cholesterol(mg)": 1000}

DUPLICATE_KEY = [
    "brand_owner", "brand_name", "description", "serving_size",
    "Energy(kcal)", "Carbohydrate(g)", "Total fat(g)", "Protein(g)", "Sodium(mg)", "Calcium(mg)",
]

# The stratification pattern is built in this order; it fixes which rows land in test.
SPLIT_TARGETS = ["Calcium(mg)", "Iron(mg)", "Fiber(g)"]
SPLIT_COL = "split"
TRAIN, TEST, EXCLUDED = "train", "test", "excluded"


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce")


def filter_valid(df: pd.DataFrame, nutrients=VALIDITY_NUTRIENTS) -> pd.DataFrame:
    """Drop implausible nutrient profiles. A rule applies only if all its nutrients are listed."""
    nutrients = list(nutrients)
    missing = [c for c in nutrients if c not in df.columns]
    if missing:
        raise KeyError(f"validity nutrients not in the table: {missing}")
    use = set(nutrients)
    v = {c: _num(df, c) for c in nutrients}

    def ok(c):
        return v[c].notna() & (v[c] >= 0)

    invalid = pd.Series(False, index=df.index)

    energy, carb, fat, protein = "Energy(kcal)", "Carbohydrate(g)", "Total fat(g)", "Protein(g)"
    if energy in use:
        invalid |= ok(energy) & (v[energy] > 1080)
    if {energy, carb, fat, protein} <= use:
        calc = v[carb] * 4 + v[fat] * 9 + v[protein] * 4
        both = ok(energy) & ok(carb) & ok(fat) & ok(protein)
        invalid |= both & ~((calc * 0.8 <= v[energy]) & (v[energy] <= calc * 1.2))
    if fat in use:
        components = [c for c in FAT_COMPONENTS if c in use]
        for c in components:
            if c != "Cholesterol(mg)":
                invalid |= ok(fat) & ok(c) & (v[fat] < v[c])
        if components:
            total = sum(v[c].fillna(0) / FAT_COMPONENTS[c] for c in components)
            invalid |= ok(fat) & (total > v[fat])
    macros = [c for c in (carb, fat, protein) if c in use]
    if macros:
        invalid |= sum(v[c].fillna(0) for c in macros) >= 100.0001
    return df.loc[~invalid].reset_index(drop=True)


def remove_outliers(df: pd.DataFrame, n_sd: float = 3.0) -> pd.DataFrame:
    """One-sided mean + n_sd * SD cut on each target, applied jointly."""
    keep = np.ones(len(df), dtype=bool)
    for col in TARGETS:
        values = _num(df, col)
        keep &= (values <= values.mean() + n_sd * values.std()).to_numpy()
    return df[keep].reset_index(drop=True)


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """One record per product, keeping the first occurrence."""
    return df.drop_duplicates(DUPLICATE_KEY, keep="first").reset_index(drop=True)


def prepare(df: pd.DataFrame, validity_nutrients=VALIDITY_NUTRIENTS,
            outlier_removal: bool = True) -> tuple[pd.DataFrame, dict]:
    counts = {"input": len(df)}
    df = filter_valid(df, validity_nutrients)
    counts["valid"] = len(df)
    if outlier_removal:
        df = remove_outliers(df)
        counts["outliers_removed"] = len(df)
    df = remove_duplicates(df)
    counts["duplicates_removed"] = len(df)
    return df, counts


def assign_split(df: pd.DataFrame, seed: int = 42, test_size: float = 0.2) -> pd.Series:
    """80/20 split stratified on the targets' zero pattern; rows missing a target are excluded."""
    y = df[SPLIT_TARGETS].apply(pd.to_numeric, errors="coerce")
    pos = np.flatnonzero(y.notna().all(axis=1).to_numpy())
    if pos.size < 10:
        raise ValueError(f"only {pos.size} rows have all three targets; cannot split")
    pattern = y.iloc[pos].le(0).astype(int).astype(str).agg("".join, axis=1).to_numpy()
    stratify = pattern if pd.Series(pattern).value_counts().min() >= 2 else None
    _, test = train_test_split(pos, test_size=test_size, random_state=int(seed), stratify=stratify)
    out = np.full(len(df), EXCLUDED, dtype=object)
    out[pos] = TRAIN
    out[test] = TEST
    return pd.Series(out, index=df.index, name=SPLIT_COL)


def train_mask(df: pd.DataFrame, seed: int = 42) -> np.ndarray:
    return (assign_split(df, seed=seed) == TRAIN).to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--food-df", type=Path, required=True)
    ap.add_argument("--out-csv", type=Path, required=True)
    ap.add_argument("--validity-nutrients", nargs="+", default=VALIDITY_NUTRIENTS,
                    help="nutrient columns the validity rules may use (default: %(default)s)")
    ap.add_argument("--no-outlier-removal", action="store_true",
                    help="skip the mean + 3 SD target cut (for a table already trimmed)")
    args = ap.parse_args()

    log_dir = args.out_csv.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"prepare_food_df_{datetime.now():%Y%m%d_%H%M%S}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(log_file), logging.StreamHandler()])
    log = logging.getLogger("nutpred")

    log.info("Reading %s", args.food_df)
    df = pd.read_csv(args.food_df, low_memory=False)
    missing = [c for c in NUT8 + TARGETS + DUPLICATE_KEY if c not in df.columns]
    if missing:
        raise SystemExit(f"--food-df is missing columns: {sorted(set(missing))}")
    log.info("validity nutrients: %s", ", ".join(args.validity_nutrients))
    log.info("outlier removal: %s", "off" if args.no_outlier_removal else "mean + 3 SD")
    df, counts = prepare(df, args.validity_nutrients, outlier_removal=not args.no_outlier_removal)
    for step, n in counts.items():
        log.info("%-20s%8s", step, f"{n:,}")
    split = assign_split(df).value_counts()
    log.info("split: %s train / %s test", f"{split.get(TRAIN, 0):,}", f"{split.get(TEST, 0):,}")
    df.to_csv(args.out_csv, index=False)
    log.info("Wrote %s", args.out_csv)


if __name__ == "__main__":
    main()
