"""Tasks 2.1 - 2.3 (owner: Nehal)

2.1  Cleaning, outliers, pdays recode
2.2  Feature engineering (contact intensity, recency band, season, ...)
2.3  Encoding / scaling pipeline and a frozen stratified 70/15/15 split
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config


# ----------------------------------------------------------------------------
# Loading and audit
# ----------------------------------------------------------------------------
def load_raw(path=config.RAW_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    if df.shape[1] == 1:                      # file used commas instead
        df = pd.read_csv(path, sep=",")
    df.columns = [c.strip().strip('"').lower() for c in df.columns]
    return df


def audit(df: pd.DataFrame) -> dict:
    """Data-quality snapshot of the RAW data (goes into the progress report)."""
    obj_cols = df.select_dtypes(include=["object", "string"]).columns
    info = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_values_total": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "unknown_counts": {
            c: int((df[c].astype(str).str.strip().str.lower() == "unknown").sum())
            for c in obj_cols if c != config.TARGET
        },
        "pdays_minus1_rows": int((df["pdays"] == -1).sum()),
        "positive_rate": float((df[config.TARGET].astype(str).str.lower() == "yes").mean()),
        "balance_negative_rows": int((df["balance"] < 0).sum()),
        "campaign_max": int(df["campaign"].max()),
        "previous_max": int(df["previous"].max()),
    }
    info["unknown_counts"] = {k: v for k, v in info["unknown_counts"].items() if v > 0}
    return info


# ----------------------------------------------------------------------------
# Task 2.1  Cleaning
# ----------------------------------------------------------------------------
def clean(df: pd.DataFrame):
    """Standardise text, encode the target, drop duplicates.

    Decision: "unknown" is KEPT as its own category. In poutcome it mostly means
    'never contacted before' and is informative, and imputing it would hide that.
    """
    df = df.copy()
    log = {"rows_before": int(len(df))}
    for c in df.select_dtypes(include=["object", "string"]).columns:
        df[c] = df[c].astype(str).str.strip().str.strip('"').str.lower()
    df[config.TARGET] = df[config.TARGET].map({"yes": 1, "no": 0})
    if df[config.TARGET].isna().any():
        raise ValueError("Target column contains values other than yes/no.")
    df[config.TARGET] = df[config.TARGET].astype(int)
    log["duplicates_removed"] = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    log["rows_after"] = int(len(df))
    return df, log


# ----------------------------------------------------------------------------
# Task 2.2  Feature engineering
# ----------------------------------------------------------------------------
SEASONS = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
           6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}
MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # pdays == -1 means "never contacted before" -> flag + band, drop the raw column
    df["previously_contacted"] = (df["pdays"] != -1).astype(int)
    df["recency_band"] = np.select(
        [df["pdays"] == -1, df["pdays"] <= 90, df["pdays"] <= 180, df["pdays"] <= 365],
        ["never", "d000_090", "d091_180", "d181_365"],
        default="d366_plus",
    )
    # total contact attempts: calls in this campaign + calls in earlier campaigns
    df["contact_intensity"] = df["campaign"] + df["previous"]
    df["season"] = df["month"].map(MONTHS).map(SEASONS)
    df["age_band"] = pd.cut(
        df["age"], bins=[0, 25, 35, 45, 55, 65, 200],
        labels=["le25", "26_35", "36_45", "46_55", "56_65", "gt65"],
    ).astype(str)
    df["has_negative_balance"] = (df["balance"] < 0).astype(int)
    return df.drop(columns=["pdays"])


# ----------------------------------------------------------------------------
# Task 2.1 / 2.3  Outliers + preprocessing pipeline
# ----------------------------------------------------------------------------
class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip columns to quantiles learned on the TRAINING data only (no leakage)."""

    def __init__(self, lower=0.0, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.low_ = np.quantile(X, self.lower, axis=0)
        self.high_ = np.quantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def build_preprocessor() -> ColumnTransformer:
    """Unfitted preprocessing pipeline. Always fit it on TRAIN data (or inside CV)."""
    return ColumnTransformer(
        transformers=[
            ("balance", Pipeline([("cap", Winsorizer(0.01, 0.99)), ("scale", StandardScaler())]),
             config.CAP_BALANCE),
            ("counts", Pipeline([("cap", Winsorizer(0.0, 0.99)), ("scale", StandardScaler())]),
             config.CAP_COUNTS),
            ("plain", StandardScaler(), config.NUMERIC_PLAIN),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), config.CATEGORICAL),
            ("bin", "passthrough", config.BINARY),
        ],
        verbose_feature_names_out=False,
    )


def outlier_report(train: pd.DataFrame) -> dict:
    """How many rows the winsorising touches (for the report)."""
    rep = {}
    for cols, lo, hi in ((config.CAP_BALANCE, 0.01, 0.99), (config.CAP_COUNTS, 0.0, 0.99)):
        for c in cols:
            low, high = np.quantile(train[c], lo), np.quantile(train[c], hi)
            rep[c] = {"lower_cap": float(low), "upper_cap": float(high),
                      "rows_capped_in_train": int(((train[c] < low) | (train[c] > high)).sum())}
    return rep


# ----------------------------------------------------------------------------
# Task 2.3  Frozen stratified 70 / 15 / 15 split
# ----------------------------------------------------------------------------
def make_splits(df: pd.DataFrame):
    train, temp = train_test_split(
        df, test_size=0.30, stratify=df[config.TARGET], random_state=config.SEED)
    val, test = train_test_split(
        temp, test_size=0.50, stratify=temp[config.TARGET], random_state=config.SEED)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def save_splits(train, val, test):
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_csv(config.PROC_DIR / f"{name}.csv", index=False)
    summary = pd.DataFrame({
        "split": ["train", "val", "test"],
        "rows": [len(train), len(val), len(test)],
        "positives": [int(train[config.TARGET].sum()), int(val[config.TARGET].sum()),
                      int(test[config.TARGET].sum())],
    })
    summary["positive_rate_pct"] = (100 * summary["positives"] / summary["rows"]).round(2)
    summary["share_of_data_pct"] = (100 * summary["rows"] / summary["rows"].sum()).round(1)
    summary.to_csv(config.OUT_DIR / "split_summary.csv", index=False)
    return summary


def load_splits():
    """Used by the modelling scripts."""
    return tuple(pd.read_csv(config.PROC_DIR / f"{n}.csv") for n in ("train", "val", "test"))


def get_xy(df: pd.DataFrame, include_duration: bool = False):
    cols = config.FEATURES + (config.LEAKY_COLUMNS if include_duration else [])
    return df[cols].copy(), df[config.TARGET].to_numpy()


# ----------------------------------------------------------------------------
def main(csv_path):
    raw = load_raw(csv_path)
    raw_audit = audit(raw)

    df, clean_log = clean(raw)
    df = engineer(df)
    train, val, test = make_splits(df)
    summary = save_splits(train, val, test)

    prep = build_preprocessor().fit(train[config.FEATURES])
    n_features = len(prep.get_feature_names_out())
    joblib.dump(prep, config.OUT_DIR / "preprocessor_fitted_on_train.joblib")
    (config.OUT_DIR / "feature_names.txt").write_text("\n".join(prep.get_feature_names_out()))

    report = {
        "raw_audit": raw_audit,
        "cleaning": clean_log,
        "outliers": outlier_report(train),
        "engineered_features": ["previously_contacted", "recency_band", "contact_intensity",
                                "season", "age_band", "has_negative_balance"],
        "model_input_columns_after_encoding": n_features,
        "random_seed": config.SEED,
        "duration_excluded_from_features": True,
    }
    (config.OUT_DIR / "data_prep_report.json").write_text(json.dumps(report, indent=2))

    print(json.dumps(report, indent=2))
    print("\nSplit summary:\n", summary.to_string(index=False))
    print(f"\nSaved splits to {config.PROC_DIR} and reports to {config.OUT_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(config.RAW_CSV), help="path to bank-full.csv")
    main(ap.parse_args().csv)
