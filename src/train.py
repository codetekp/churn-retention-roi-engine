"""Train and benchmark two interpretable models with 5-fold stratified CV, then test once."""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.config import (CV_FOLDS, RANDOM_STATE, RF_DEFAULT_DEPTH, RF_DEPTH_GRID,
                        RF_MIN_SAMPLES_LEAF, RF_N_ESTIMATORS)
from src.features import build_preprocessor, pretty_name

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- model builders
def make_logistic() -> Pipeline:
    clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)
    return Pipeline([("prep", build_preprocessor()), ("clf", clf)])


def make_forest(max_depth: int = RF_DEFAULT_DEPTH, n_estimators: int = RF_N_ESTIMATORS) -> Pipeline:
    clf = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=RF_MIN_SAMPLES_LEAF,
        class_weight="balanced", n_jobs=1, random_state=RANDOM_STATE,
    )  # single-threaded trees; parallelism happens one level up (CV folds) to avoid nesting
    return Pipeline([("prep", build_preprocessor()), ("clf", clf)])


def cv_splitter() -> StratifiedKFold:
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def tune_forest_depth(X, y) -> tuple[int, dict]:
    """Pick the shallowest-sensible depth by CV ROC-AUC (train data only)."""
    search = GridSearchCV(make_forest(), {"clf__max_depth": RF_DEPTH_GRID},
                          scoring="roc_auc", cv=cv_splitter(), n_jobs=-1)
    search.fit(X, y)
    scores = dict(zip(RF_DEPTH_GRID, search.cv_results_["mean_test_score"].round(4).tolist()))
    best = search.best_params_["clf__max_depth"]
    log.info("RF depth search (CV ROC-AUC): %s -> best max_depth=%d", scores, best)
    return best, scores


# --------------------------------------------------------------------------- metrics
def classification_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "recall": recall_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred),
    }


def cross_validate_oof(model: Pipeline, X, y) -> tuple[pd.DataFrame, np.ndarray]:
    """5-fold CV on train. The whole Pipeline is refitted per fold, so each validation fold
    is imputed/scaled/encoded with statistics from the other 4 folds only.
    Returns per-fold metrics and out-of-fold probabilities (used for threshold tuning)."""
    oof = np.zeros(len(y))
    rows = []
    for fold, (tr, va) in enumerate(cv_splitter().split(X, y), start=1):
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        rows.append({"fold": fold, **classification_metrics(y.iloc[va], oof[va])})
    return pd.DataFrame(rows), oof


def measure_latency(model: Pipeline, X, repeats: int = 30) -> dict:
    """Batch latency (whole test set) and single-customer latency, in milliseconds."""
    t0 = time.perf_counter()
    model.predict_proba(X)
    batch_ms = (time.perf_counter() - t0) * 1000
    one = X.iloc[[0]]
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.predict_proba(one)
        times.append((time.perf_counter() - t0) * 1000)
    return {"batch_ms_per_1k": batch_ms / len(X) * 1000, "single_ms": float(np.median(times))}


# --------------------------------------------------------------------------- explanations
def logistic_coefficients(model: Pipeline) -> pd.DataFrame:
    names = model.named_steps["prep"].get_feature_names_out()
    coefs = model.named_steps["clf"].coef_[0]
    df = pd.DataFrame({"feature": [pretty_name(n) for n in names], "coefficient": coefs,
                       "odds_ratio": np.exp(coefs)})
    return df.sort_values("coefficient", ascending=False, ignore_index=True)


def forest_importances(model: Pipeline) -> pd.DataFrame:
    names = model.named_steps["prep"].get_feature_names_out()
    imp = model.named_steps["clf"].feature_importances_
    df = pd.DataFrame({"feature": [pretty_name(n) for n in names], "importance": imp})
    return df.sort_values("importance", ascending=False, ignore_index=True)


# --------------------------------------------------------------------------- benchmark
def evaluate_model(name: str, model: Pipeline, X_train, y_train, X_test, y_test) -> dict:
    folds, oof = cross_validate_oof(model, X_train, y_train)
    model.fit(X_train, y_train)
    p_train = model.predict_proba(X_train)[:, 1]
    p_test = model.predict_proba(X_test)[:, 1]
    train_m = classification_metrics(y_train, p_train)
    test_m = classification_metrics(y_test, p_test)
    result = {
        "name": name,
        "model": model,
        "cv_folds": folds,
        "cv_mean": folds.drop(columns="fold").mean().to_dict(),
        "cv_std": folds.drop(columns="fold").std().to_dict(),
        "oof": oof,
        "train": train_m,
        "test": test_m,
        "overfit_gap_auc": train_m["roc_auc"] - test_m["roc_auc"],
        "p_test": p_test,
        "latency": measure_latency(model, X_test),
    }
    log.info("%s | CV ROC-AUC %.3f | Test ROC-AUC %.3f | gap %.3f", name,
             result["cv_mean"]["roc_auc"], test_m["roc_auc"], result["overfit_gap_auc"])
    return result


def benchmark(X_train, y_train, X_test, y_test, tune: bool = True) -> dict:
    """Return {'logistic_regression': result, 'random_forest': result, 'rf_depth_search': ...}."""
    depth, depth_scores = tune_forest_depth(X_train, y_train) if tune else (RF_DEFAULT_DEPTH, {})
    results = {
        "logistic_regression": evaluate_model("Logistic Regression", make_logistic(),
                                              X_train, y_train, X_test, y_test),
        "random_forest": evaluate_model(f"Random Forest (depth={depth})", make_forest(depth),
                                        X_train, y_train, X_test, y_test),
    }
    results["random_forest"]["max_depth"] = depth
    results["random_forest"]["depth_search"] = depth_scores
    return results
