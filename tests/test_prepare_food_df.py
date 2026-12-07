import numpy as np
import pandas as pd
import pytest

from nutpred.prepare_food_df import (
    NUT8, TARGETS, VALIDITY_NUTRIENTS, assign_split, filter_valid, remove_duplicates, remove_outliers,
)


def panel(**overrides):
    row = {"Energy(kcal)": 500.0, "Carbohydrate(g)": 60.0, "Total fat(g)": 25.0, "Protein(g)": 6.0,
           "Sodium(mg)": 400.0, "Total sugar(g)": 2.0, "Saturated fatty acids(g)": 3.0,
           "Cholesterol(mg)": 0.0, "Trans fatty acids(g)": 0.0}
    row.update(overrides)
    return row


@pytest.mark.parametrize("bad", [
    {"Energy(kcal)": 1100.0},
    {"Energy(kcal)": 200.0},
    {"Saturated fatty acids(g)": 30.0},
    {"Saturated fatty acids(g)": 20.0, "Cholesterol(mg)": 6000.0},
    {"Carbohydrate(g)": 80.0, "Total fat(g)": 20.0, "Protein(g)": 5.0, "Energy(kcal)": 520.0},
])
def test_validity_rules_drop_implausible_profiles(bad):
    df = pd.DataFrame([panel(), panel(**bad)])
    assert len(filter_valid(df)) == 1


def test_trans_fat_is_checked_only_when_reported():
    df = pd.DataFrame([panel(**{"Trans fatty acids(g)": 30.0}), panel(**{"Trans fatty acids(g)": np.nan})])
    assert len(filter_valid(df)) == 1
    assert len(filter_valid(df.drop(columns="Trans fatty acids(g)"))) == 2
    assert len(filter_valid(df, [c for c in VALIDITY_NUTRIENTS if c != "Trans fatty acids(g)"])) == 2


def test_validity_rule_is_skipped_when_a_nutrient_is_missing():
    df = pd.DataFrame([panel(**{"Energy(kcal)": np.nan})])
    assert len(filter_valid(df)) == 1


def test_outlier_cut_is_one_sided():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({t: rng.uniform(1, 2, 200) for t in TARGETS})
    df.loc[:9, TARGETS] = 0.0
    df.loc[10, "Iron(mg)"] = 1000.0
    out = remove_outliers(df)
    assert len(out) == 199 and (out[TARGETS] == 0).all(axis=1).sum() == 10


def test_duplicates_keep_the_first_occurrence():
    base = {"brand_owner": "A", "brand_name": "B", "description": "chips", "serving_size": 28.0, **panel(),
            "Calcium(mg)": 10.0}
    df = pd.DataFrame([{**base, "fdc_id": 1, "Iron(mg)": 1.0}, {**base, "fdc_id": 2, "Iron(mg)": 2.0},
                       {**base, "fdc_id": 3, "Sodium(mg)": 401.0}])
    assert remove_duplicates(df)["fdc_id"].tolist() == [1, 3]


def test_split_is_80_20_stratified_and_deterministic():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({t: np.where(rng.random(1000) < 0.3, 0.0, rng.uniform(1, 9, 1000)) for t in TARGETS})
    df.loc[5, "Iron(mg)"] = np.nan
    a, b = assign_split(df), assign_split(df.sample(frac=1, random_state=0).sort_index())
    assert a.tolist() == b.tolist()
    assert a[5] == "excluded" and (a == "test").sum() == 200
    zero = df["Calcium(mg)"].eq(0)
    assert abs(zero[a == "train"].mean() - zero[a == "test"].mean()) < 0.02


def test_panel_constants():
    assert len(NUT8) == 8 and TARGETS == ["Calcium(mg)", "Fiber(g)", "Iron(mg)"]
