"""Shared helpers for Sprint 4 (23 Nov - 7 Dec 2026).

Needs the Sprint 2 splits (data/processed/) and the Sprint 3 outputs
(outputs/models/final_scorer_calibrated.joblib, outputs/chosen_thresholds.json).

IMPORTANT: only final_test_eval.py (task 4.1) is allowed to use the TEST split.
All other Sprint 4 scripts use the TRAIN split (descriptive analysis) or the
VALIDATION split (model behaviour, fairness).
"""
import json

import joblib
import numpy as np
import pandas as pd

import config
import data_prep
import sprint3_common as sc

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTH_ORDER = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
# columns that identify a customer row uniquely in bank-full.csv (checked: no duplicates)
KEY = ["age", "job", "marital", "education", "default", "balance", "housing", "loan",
       "contact", "day", "month", "duration", "campaign", "previous", "poutcome", config.TARGET]


def load_final_scorer():
    return joblib.load(sc.MODEL_DIR / "final_scorer_calibrated.joblib")


def load_thresholds():
    """Returns (scorer name, {rule name: probability threshold}) chosen in Sprint 3."""
    d = json.loads((config.OUT_DIR / "chosen_thresholds.json").read_text())
    name = d.pop("scorer")
    return name, {k: float(v) for k, v in d.items()}


def rule_threshold(rules, prefix):
    """Find a threshold rule by the start of its name, e.g. 'Best F1' or 'Reach'."""
    for k, v in rules.items():
        if k.startswith(prefix):
            return k, v
    raise KeyError(f"No threshold rule starting with {prefix!r} in {list(rules)}")


def add_weekday(df):
    """Adds 'weekday' (0=Mon) and 'weekday_name'.

    bank-full.csv has no weekday column, but the file is in date order
    (May 2008 - Nov 2010). The year is inferred by counting how often the month
    number goes backwards, then the weekday is computed from year/month/day and
    matched back to each customer row. Rows that cannot be matched get NaN.
    """
    if not config.RAW_CSV.exists():
        raise FileNotFoundError(
            f"{config.RAW_CSV} not found. Upload bank-full.csv to data/raw/ again "
            "(it is needed to work out the weekday of each call).")
    raw, _ = data_prep.clean(data_prep.load_raw())
    month = raw["month"].map(data_prep.MONTHS)
    year = 2008 + (month.diff().fillna(0) < 0).cumsum()
    dates = pd.to_datetime(pd.DataFrame({"year": year, "month": month, "day": raw["day"]}),
                           errors="coerce")
    raw["weekday"] = dates.dt.dayofweek
    table = raw[KEY + ["weekday"]].drop_duplicates(KEY, keep=False)
    out = df.merge(table, on=KEY, how="left")
    assert len(out) == len(df), "weekday merge changed the number of rows"
    out["weekday_name"] = out["weekday"].map(dict(enumerate(WEEKDAYS)))
    print(f"Weekday inferred for {out['weekday'].notna().sum()} of {len(out)} rows "
          f"({out['weekday'].isna().sum()} unmatched).")
    return out


def rate_table(df, col, order=None, min_n=1):
    """Customers, subscribers and yes-rate per group of one column."""
    g = df.groupby(col)[config.TARGET].agg(customers="size", subscribers="sum")
    g["yes_rate_pct"] = 100 * g["subscribers"] / g["customers"]
    g = g[g["customers"] >= min_n]
    if order is not None:
        g = g.reindex([o for o in order if o in g.index])
    return g.reset_index()
