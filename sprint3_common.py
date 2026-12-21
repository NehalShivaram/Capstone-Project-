"""Shared helpers for Sprint 3 (9 - 23 Nov 2026): model building and tuning.

Uses the frozen splits from Sprint 2 (data/processed/). The TEST split is never used here.
Set the environment variable SPRINT3_QUICK=1 for a very fast smoke test (small sample,
2 search iterations). Do NOT use it for the results you report.
"""
import json
import os
import time

import joblib
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

import config
import data_prep
import evaluation

QUICK = os.environ.get("SPRINT3_QUICK") == "1"
MODEL_DIR = config.OUT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
N_FOLDS_TUNE = 3

NAMES = {
    "logistic_regression": "Logistic regression (Sprint 2 baseline)",
    "decision_tree": "Decision tree (Sprint 2 baseline)",
    "random_forest": "Random forest (tuned)",
    "xgboost": "XGBoost (tuned)",
    "lightgbm": "LightGBM (tuned)",
    "hist_gradient_boosting": "Hist. gradient boosting (tuned)",
    "mlp": "Neural network MLP (tuned)",
}


def n_iter(normal):
    return 2 if QUICK else normal


def load_data(include_duration=False):
    """Train and validation features/labels (call duration excluded unless asked)."""
    train, val, _ = data_prep.load_splits()
    if QUICK:
        train, _ = train_test_split(train, train_size=6000, stratify=train[config.TARGET],
                                    random_state=config.SEED)
        print("QUICK MODE: using 6,000 training rows - results are NOT for the report.")
    X_tr, y_tr = data_prep.get_xy(train, include_duration)
    X_va, y_va = data_prep.get_xy(val, include_duration)
    return X_tr, y_tr, X_va, y_va


def tune_model(slug, model, param_dist, X_tr, y_tr, X_va, y_va, iterations):
    """Randomised search on the training split (3-fold CV, scored by PR-AUC),
    then evaluation of the best model on the validation split."""
    pipe = Pipeline([("prep", data_prep.build_preprocessor()), ("model", model)])
    grid = {f"model__{k}": v for k, v in param_dist.items()}
    cv = StratifiedKFold(n_splits=N_FOLDS_TUNE, shuffle=True, random_state=config.SEED)
    search = RandomizedSearchCV(
        pipe, grid, n_iter=iterations, scoring="average_precision", cv=cv,
        random_state=config.SEED, n_jobs=1, refit=True, error_score="raise")
    start = time.time()
    search.fit(X_tr, y_tr)
    minutes = (time.time() - start) / 60

    best = search.best_estimator_
    p_val = best.predict_proba(X_va)[:, 1]
    metrics = evaluation.evaluate(y_va, p_val)
    joblib.dump(best, MODEL_DIR / f"{slug}.joblib")

    params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    row = {
        "Model": NAMES[slug],
        "Search iterations": iterations,
        "Tuning CV PR-AUC": search.best_score_,
        "Tuning time (min)": round(minutes, 1),
        **{f"Val {k}": v for k, v in metrics.items()},
        "Best parameters": json.dumps(params, default=str),
    }
    return row, best, p_val


def save_rows(rows, filename):
    df = pd.DataFrame(rows)
    df.round(4).to_csv(config.OUT_DIR / filename, index=False)
    pd.set_option("display.width", 220, "display.max_columns", 20, "display.max_colwidth", 60)
    show = [c for c in df.columns if c != "Best parameters"]
    print("\n", df[show].round(3).to_string(index=False))
    print(f"\nSaved {config.OUT_DIR / filename}")
    return df
