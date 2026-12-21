"""Task 5.5 - scoring link: from raw customer rows to a ranked call list.

A bank file in the same format as bank-full.csv (semicolon-separated) goes in; a ranked list
comes out. 'y' and 'duration' are NOT needed (duration is only known after a call).

Required columns: age, job, marital, education, default, balance, housing, loan, contact,
day, month, campaign, pdays, previous, poutcome.
"""
import numpy as np
import pandas as pd

import config
import cost_config as cc
import data_prep
import sprint4_common as s4

RAW_NEEDED = ["age", "job", "marital", "education", "default", "balance", "housing", "loan",
              "contact", "day", "month", "campaign", "pdays", "previous", "poutcome"]
TIER_LABELS = {
    "A": "Call first",
    "B": "Call next",
    "C": "Call if capacity allows",
    "D": "Do not call",
}


def read_customer_file(file_like):
    """Reads a customer CSV (semicolon or comma separated)."""
    df = pd.read_csv(file_like, sep=";")
    if df.shape[1] == 1:
        try:
            file_like.seek(0)
        except Exception:
            pass
        df = pd.read_csv(file_like, sep=",")
    return df


def prepare_new_customers(raw):
    """Applies the same cleaning and feature engineering as training. Returns model features."""
    df = raw.copy()
    df.columns = [str(c).strip().strip('"').lower() for c in df.columns]
    missing = [c for c in RAW_NEEDED if c not in df.columns]
    if missing:
        raise ValueError(f"The customer file is missing these columns: {missing}")
    for c in df.select_dtypes(include=["object", "string"]).columns:
        df[c] = df[c].astype(str).str.strip().str.strip('"').str.lower()
    feats = data_prep.engineer(df)
    return feats[config.FEATURES]


def score_customers(raw, scorer=None):
    """Predicted chance (0-1) that each customer subscribes."""
    scorer = scorer or s4.load_final_scorer()
    return scorer.predict_proba(prepare_new_customers(raw))[:, 1]


def tier_cutoffs():
    """Probability cut-offs for tiers A, B, C (from the Sprint 3 threshold rules)."""
    _, rules = s4.load_thresholds()
    a = s4.rule_threshold(rules, "Best F1")[1]
    b = s4.rule_threshold(rules, "Precision")[1]
    c = s4.rule_threshold(rules, "Reach")[1]
    a, b, c = sorted([a, b, c], reverse=True)          # A highest, C lowest
    return a, b, c


def assign_tier(p, cutoffs=None):
    a, b, c = cutoffs or tier_cutoffs()
    p = np.asarray(p)
    return np.select([p >= a, p >= b, p >= c], ["A", "B", "C"], default="D")


def ranked_list(raw, call_cost=cc.CALL_COST, subscription_value=cc.SUBSCRIPTION_VALUE,
                scorer=None, id_column=None):
    """Ranked call list: best customers first, with tier, action and expected net value."""
    p = score_customers(raw, scorer)
    cols = [c for c in ["age", "job", "marital", "contact", "month", "poutcome", "previous", "campaign"]
            if c in [str(x).strip().lower() for x in raw.columns]]
    info = raw.copy()
    info.columns = [str(c).strip().strip('"').lower() for c in info.columns]
    out = info[cols].copy()
    out.insert(0, "customer_row", (info[id_column].to_numpy() if id_column else np.arange(1, len(info) + 1)))
    out.insert(1, "chance_of_yes_pct", np.round(100 * p, 2))
    tier = assign_tier(p)
    out.insert(2, "tier", tier)
    out.insert(3, "action", [TIER_LABELS[t] for t in tier])
    out["expected_net_value_euro"] = np.round(
        p * subscription_value - cc.EXPECTED_CALLS_PER_CUSTOMER * call_cost, 2)
    out = out.sort_values("chance_of_yes_pct", ascending=False, kind="mergesort").reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out
