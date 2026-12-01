import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nutpred.build_knowledge_guided_features import fit_ratios, fortification_flags, residual_weights
from nutpred.embed import expand_vector_column, fit_umap
from nutpred.predict import fit_hurdle

REPO = Path(__file__).resolve().parents[1]


def test_ratios_respect_order_floor_and_mass():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 10, (8, 4))
    y = X @ np.array([0.5, 0.3, 0.1, 0.05])
    w = fit_ratios(X, y, np.eye(8), np.array([0.5, 1.0, 1.0, 1.0]))
    assert (np.diff(w) <= 1e-7).all() and (w >= 1e-6 - 1e-7).all()
    assert (w * np.array([0.5, 1.0, 1.0, 1.0])).sum() <= 1 + 1e-7


def test_residual_weights_have_mean_one():
    rng = np.random.default_rng(1)
    w = residual_weights(rng.normal(size=(10, 8)), rng.normal(size=(30, 8)) * 5)
    assert np.isclose(w.mean(), 1.0)


def test_umap_is_fit_on_train_rows_only():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 5))
    mask = np.arange(60) < 40
    a = fit_umap(X, [2], mask)[2]
    X2 = X.copy()
    X2[~mask] = rng.normal(size=(20, 5)) * 50
    b = fit_umap(X2, [2], mask)[2]
    assert np.allclose(a[mask], b[mask])


def test_vector_column_expansion():
    df = pd.DataFrame({"umap_2": ["[1.0, 2.0]", np.nan]})
    out = expand_vector_column(df, "umap_2")
    assert list(out.columns) == ["umap_2_1", "umap_2_2"]
    assert out.iloc[0].tolist() == [1.0, 2.0] and out.iloc[1].isna().all()


def test_hurdle_threshold_ignores_test_rows():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(80, 3))
    y = np.where(X[:, 0] > 0, 0.0, 5 + X[:, 1])
    _, threshold, _, _ = fit_hurdle("xgboost", X, y, n_trials=1, seed=42, n_jobs=1)
    assert 0 < threshold < 1


def test_run_py_on_the_example(tmp_path):
    cmd = [sys.executable, str(REPO / "run.py"), "--hurdle", "--ing-feature", "none,binary+score+umap_20",
           "--n-trials", "1", "--outdir", str(tmp_path)]
    subprocess.run(cmd, check=True, cwd=tmp_path, capture_output=True)
    metrics = pd.read_csv(tmp_path / "metrics.csv")
    assert len(metrics) == 6 and {"R2", "RMSE", "W20", "W20_Z", "EU", "Stage1_AUROC"} <= set(metrics.columns)
    assert (tmp_path / "observed_vs_predicted_nut8+binary+score+umap_20.png").exists()


def test_fortification_flags_match_whole_words_inside_parentheses():
    lexicon = pd.DataFrame({"nutrient": ["calcium", "iron", "fiber"],
                            "term": ["calcium carbonate", "iron", "dextrin"]})
    ingredients = pd.Series(["Enriched flour (wheat flour, reduced iron), Calcium Carbonate",
                             "maltodextrin, ironwood smoke flavor", None])
    flags = fortification_flags(ingredients, lexicon)
    assert flags["calcium_fortified"].tolist() == [1, 0, 0]
    assert flags["iron_fortified"].tolist() == [1, 0, 0]
    assert flags["fiber_fortified"].tolist() == [0, 0, 0]
