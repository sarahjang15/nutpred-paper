"""Optuna-tuned regressors, single-stage or hurdle (zero classifier + positive-value regressor)."""
from __future__ import annotations

import logging
import warnings
from typing import Dict, List

import numpy as np
import optuna
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, TunedThresholdClassifierCV
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from xgboost import XGBClassifier, XGBRegressor

from nutpred.metrics import F1_THRESHOLDS, classifier_metrics, regression_metrics
from nutpred.prepare_food_df import SPLIT_COL, TEST, TRAIN

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", module="xgboost")
logger = logging.getLogger(__name__)

MODEL_TYPES = ["xgboost", "random_forest", "hist_gradient_boosting", "knn", "mlp", "support_vector", "linear"]
CV_FOLDS = 3
MIN_TUNE_ROWS = 20
XGB_UNTUNED = dict(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
                   min_child_weight=1.0, gamma=0.0, reg_alpha=0.0, reg_lambda=1.0)


def _zero_or_log(trial, name, low, high):
    if trial.suggest_categorical(f"{name}_is_zero", [True, False]):
        return 0.0
    return float(trial.suggest_float(f"{name}_pos", low, high, log=True))


def suggest_params(model_type: str, trial, stage: str, allow_tweedie: bool = False) -> dict:
    """Search spaces of Supplementary Table S1."""
    if model_type == "xgboost":
        params = {}
        if stage == "regressor" and allow_tweedie:
            params["objective"] = trial.suggest_categorical("objective", ["reg:squarederror", "reg:tweedie"])
        params.update(
            n_estimators=int(trial.suggest_int("n_estimators", 200, 5000, log=True)),
            max_depth=int(trial.suggest_int("max_depth", 3, 16)),
            learning_rate=float(trial.suggest_float("learning_rate", 1e-3, 0.3, log=True)),
            subsample=float(trial.suggest_float("subsample", 0.5, 1.0)),
            colsample_bytree=float(trial.suggest_float("colsample_bytree", 0.5, 1.0)),
            min_child_weight=float(trial.suggest_float("min_child_weight", 0.1, 64.0, log=True)),
            gamma=_zero_or_log(trial, "gamma", 1e-8, 10.0),
            reg_alpha=_zero_or_log(trial, "reg_alpha", 1e-8, 10.0),
            reg_lambda=float(trial.suggest_float("reg_lambda", 1e-3, 100.0, log=True)),
        )
        if params.get("objective") == "reg:tweedie":
            params["tweedie_variance_power"] = float(trial.suggest_float("tweedie_variance_power", 1.1, 1.8))
        return params
    if model_type == "random_forest":
        depth = trial.suggest_categorical("max_depth", [None, 5, 8, 12, 18, 26, 36])
        return dict(
            n_estimators=int(trial.suggest_int("n_estimators", 100, 1200, log=True)),
            max_depth=depth,
            min_samples_split=int(trial.suggest_int("min_samples_split", 2, 24)),
            min_samples_leaf=int(trial.suggest_int("min_samples_leaf", 1, 16)),
            max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5, 0.75, 1.0]),
            bootstrap=bool(trial.suggest_categorical("bootstrap", [True, False])),
        )
    if model_type == "hist_gradient_boosting":
        return dict(
            max_iter=int(trial.suggest_int("max_iter", 50, 700, log=True)),
            learning_rate=float(trial.suggest_float("learning_rate", 0.005, 0.25, log=True)),
            max_leaf_nodes=int(trial.suggest_int("max_leaf_nodes", 7, 63)),
            max_depth=trial.suggest_categorical("max_depth", [None, 3, 5, 8, 12]),
            min_samples_leaf=int(trial.suggest_int("min_samples_leaf", 5, 80)),
            l2_regularization=float(trial.suggest_float("l2_regularization", 1e-8, 10.0, log=True)),
        )
    if model_type == "linear":
        if stage == "classifier":
            return dict(C=float(trial.suggest_float("C", 1e-3, 100.0, log=True)),
                        class_weight=trial.suggest_categorical("class_weight", ["balanced", None]))
        return dict(alpha=float(trial.suggest_float("alpha", 1e-5, 1e3, log=True)))
    if model_type == "support_vector":
        params = dict(kernel=trial.suggest_categorical("kernel", ["rbf", "linear"]),
                      C=float(trial.suggest_float("C", 1e-2, 100.0, log=True)))
        if params["kernel"] == "rbf":
            params["gamma"] = trial.suggest_categorical("gamma", ["scale", "auto"])
        if stage == "classifier":
            params.update(class_weight="balanced", probability=True)
        else:
            params["epsilon"] = float(trial.suggest_float("epsilon", 1e-3, 2.0, log=True))
        return params
    if model_type == "knn":
        params = dict(n_neighbors=trial.suggest_int("n_neighbors", 3, 50, log=True),
                      weights=trial.suggest_categorical("weights", ["uniform", "distance"]),
                      metric=trial.suggest_categorical("metric", ["euclidean", "manhattan", "minkowski"]))
        if params["metric"] == "minkowski":
            params["p"] = trial.suggest_int("p", 1, 3)
        return params
    if model_type == "mlp":
        n_layers = trial.suggest_int("n_layers", 1, 3)
        layers = [trial.suggest_categorical("first_units", [64, 128, 256, 512])]
        for _ in range(1, n_layers):
            layers.append(max(16, layers[-1] // 2))
        return dict(
            hidden_layer_sizes=tuple(layers),
            activation=trial.suggest_categorical("activation", ["relu", "tanh"]),
            alpha=float(trial.suggest_float("alpha", 1e-5, 1e-1, log=True)),
            learning_rate_init=float(trial.suggest_float("learning_rate_init", 1e-4, 5e-2, log=True)),
            batch_size=trial.suggest_categorical("batch_size", [32, 64, 128, 256]),
            solver="adam", max_iter=2000, learning_rate="adaptive", early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=20,
        )
    raise ValueError(f"unknown model type {model_type!r}")


def _scaled(estimator):
    return Pipeline([("scale", StandardScaler()), ("model", estimator)])


def make_estimator(model_type: str, params: dict, stage: str, seed: int, n_jobs: int, scale_pos_weight=1.0):
    clf = stage == "classifier"
    if model_type == "xgboost":
        if clf:
            return XGBClassifier(objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                                 random_state=seed, scale_pos_weight=float(scale_pos_weight), n_jobs=n_jobs, **params)
        p = dict(params)
        return XGBRegressor(objective=p.pop("objective", "reg:squarederror"), tree_method="hist",
                            random_state=seed, n_jobs=n_jobs, **p)
    if model_type == "random_forest":
        if clf:
            return RandomForestClassifier(random_state=seed, class_weight="balanced_subsample", n_jobs=n_jobs, **params)
        return RandomForestRegressor(random_state=seed, n_jobs=n_jobs, **params)
    if model_type == "hist_gradient_boosting":
        cls = HistGradientBoostingClassifier if clf else HistGradientBoostingRegressor
        return cls(random_state=seed, **params)
    if model_type == "linear":
        if clf:
            return _scaled(LogisticRegression(max_iter=5000, solver="lbfgs", random_state=seed, **params))
        return _scaled(Ridge(random_state=seed, **params))
    if model_type == "support_vector":
        if clf:
            return _scaled(SVC(random_state=seed, cache_size=1000, **params))
        return _scaled(SVR(cache_size=1000, **params))
    if model_type == "knn":
        cls = KNeighborsClassifier if clf else KNeighborsRegressor
        return _scaled(cls(n_jobs=n_jobs, **params))
    if model_type == "mlp":
        cls = MLPClassifier if clf else MLPRegressor
        return _scaled(cls(random_state=seed, **params))
    raise ValueError(f"unknown model type {model_type!r}")


def positive_proba(model, X) -> np.ndarray:
    proba = model.predict_proba(X)
    classes = list(getattr(model, "classes_", []))
    if 1 in classes:
        return proba[:, classes.index(1)]
    if proba.ndim == 2 and proba.shape[1] >= 2:
        return proba[:, 1]
    return np.zeros(X.shape[0])


def tune_classifier(model_type, X, y, n_trials, seed, n_jobs):
    """Returns (best classifier, unfitted, best mean CV AUROC, CV folds); a fitted dummy and no folds
    when a class has fewer than two rows."""
    y = np.asarray(y).astype(int)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if len(np.unique(y)) < 2 or min(n_pos, n_neg) < 2:
        return DummyClassifier(strategy="most_frequent").fit(X, y), np.nan, None
    folds = StratifiedKFold(n_splits=max(2, min(CV_FOLDS, n_pos, n_neg)), shuffle=True, random_state=seed)
    spw = n_neg / max(n_pos, 1)

    def objective(trial):
        params = suggest_params(model_type, trial, "classifier")
        trial.set_user_attr("params", params)
        scores = []
        for tr, va in folds.split(X, y):
            if len(np.unique(y[va])) < 2:
                continue
            est = make_estimator(model_type, params, "classifier", seed, n_jobs, spw).fit(X[tr], y[tr])
            scores.append(float(roc_auc_score(y[va], positive_proba(est, X[va]))))
        return float(np.mean(scores)) if scores else 0.5

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=max(1, int(n_trials)))
    best = make_estimator(model_type, study.best_trial.user_attrs["params"], "classifier", seed, n_jobs, spw)
    return best, float(study.best_value), folds


def tune_regressor(model_type, X, y, n_trials, seed, n_jobs, tune_seed=None, allow_tweedie=False):
    """Folds and sampler use tune_seed (default seed); the refit model uses seed."""
    tune_seed = seed if tune_seed is None else tune_seed
    y = np.asarray(y, float)
    if len(y) < MIN_TUNE_ROWS:
        params = dict(XGB_UNTUNED) if model_type == "xgboost" else {}
        return make_estimator(model_type, params, "regressor", seed, n_jobs).fit(X, y)
    folds = KFold(n_splits=max(2, min(CV_FOLDS, len(y))), shuffle=True, random_state=tune_seed)

    def objective(trial):
        params = suggest_params(model_type, trial, "regressor", allow_tweedie)
        trial.set_user_attr("params", params)
        scores = []
        for tr, va in folds.split(X):
            est = make_estimator(model_type, params, "regressor", tune_seed, n_jobs).fit(X[tr], y[tr])
            pred = np.maximum(0.0, np.asarray(est.predict(X[va]), float))
            scores.append(float(np.sqrt(np.mean((y[va] - pred) ** 2))))
        return float(np.mean(scores))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=tune_seed))
    study.optimize(objective, n_trials=max(1, int(n_trials)))
    best = make_estimator(model_type, study.best_trial.user_attrs["params"], "regressor", seed, n_jobs)
    return best.fit(X, y)


def fit_hurdle(model_type, X_tr, y_tr, n_trials, seed, n_jobs):
    """Zero classifier, with the threshold maximizing mean F1 over the tuning folds, and a regressor
    on positive training rows."""
    zero_tr = (y_tr <= 0).astype(int)
    if len(np.unique(zero_tr)) < 2:
        clf = DummyClassifier(strategy="constant", constant=int(zero_tr[0])).fit(X_tr, zero_tr)
        threshold, cv_auc = 0.5, np.nan
    else:
        clf, cv_auc, folds = tune_classifier(model_type, X_tr, zero_tr, n_trials, seed, n_jobs)
        if folds is None:
            threshold = 0.5
        else:
            tuned = TunedThresholdClassifierCV(clf, scoring="f1", response_method="predict_proba",
                                               thresholds=F1_THRESHOLDS, cv=folds).fit(X_tr, zero_tr)
            clf, threshold = tuned.estimator_, float(tuned.best_threshold_)
    pos = y_tr > 0
    if not pos.any():
        reg = None
    elif pos.sum() < MIN_TUNE_ROWS:
        reg = DummyRegressor(strategy="mean").fit(X_tr[pos], y_tr[pos])
    else:
        reg = tune_regressor(model_type, X_tr[pos], y_tr[pos], n_trials, seed, n_jobs, tune_seed=seed + 1)
    return clf, threshold, cv_auc, reg


def train_and_evaluate(df: pd.DataFrame, feature_sets: Dict[str, Dict[str, List[str]]], targets: List[str],
                       model_type: str = "xgboost", hurdle: bool = False, n_trials: int = 100,
                       n_jobs: int = 1, seed: int = 42):
    """Fit one model per target and feature set on train rows, score on test rows.

    feature_sets: {name: {target: columns}}. Missing feature values take the training median.
    Returns (metrics, predictions for every row, fitted models keyed by (feature set, target)).
    """
    train = df[SPLIT_COL].eq(TRAIN).to_numpy()
    test = df[SPLIT_COL].eq(TEST).to_numpy()
    rows, preds, models = [], pd.DataFrame(index=df.index), {}
    for target in targets:
        y = df[target].to_numpy(float)
        for name, by_target in feature_sets.items():
            cols = by_target[target]
            logger.info("%s | %s (%d features)", target, name, len(cols))
            imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(df.loc[train, cols].to_numpy(float))
            X = imputer.transform(df[cols].to_numpy(float))
            row = {"Target": target, "FeatureSet": name, "Model": model_type + ("_hurdle" if hurdle else ""),
                   "N_features": len(cols), "N_test": int(test.sum())}
            if hurdle:
                clf, threshold, cv_auc, reg = fit_hurdle(model_type, X[train], y[train], n_trials, seed, n_jobs)
                prob = positive_proba(clf, X)
                is_zero = prob >= threshold
                value = np.zeros(len(X)) if reg is None else np.asarray(reg.predict(X), float)
                p = np.maximum(np.where(is_zero, 0.0, value), 0.0)
                row.update(classifier_metrics((y[test] <= 0).astype(int), is_zero[test].astype(int), prob[test]))
                row.update(Stage1_CV_AUROC=cv_auc, Stage1_Threshold=threshold)
                preds[f"{target}_zero_prob_{name}"] = prob
                models[(name, target)] = {"classifier": clf, "regressor": reg, "features": cols, "X": X}
            else:
                reg = tune_regressor(model_type, X[train], y[train], n_trials, seed, n_jobs, allow_tweedie=True)
                p = np.maximum(reg.predict(X), 0.0)
                models[(name, target)] = {"regressor": reg, "features": cols, "X": X}
            preds[f"{target}_pred_{name}"] = p
            row.update(regression_metrics(y[test], p[test], target, df.loc[test, "serving_size"],
                                          df.loc[test, "serving_size_unit"]))
            rows.append(row)
    return pd.DataFrame(rows), preds, models
