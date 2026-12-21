"""Task 2.4 (owner: Dhruv) - evaluation toolkit.

Metrics used for every model in the project:
ROC-AUC, PR-AUC, recall at a fixed precision, lift / cumulative gains by decile,
and a business metric: calls saved while still catching a target share of subscribers.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

import config


def roc_auc(y, p):
    return float(roc_auc_score(y, p))


def pr_auc(y, p):
    return float(average_precision_score(y, p))


def recall_at_precision(y, p, min_precision=config.PRECISION_TARGET):
    """Highest recall reachable while precision stays >= min_precision."""
    precision, recall, _ = precision_recall_curve(y, p)
    mask = precision >= min_precision
    return float(recall[mask].max()) if mask.any() else 0.0


def _sorted_labels(y, p):
    order = np.argsort(-np.asarray(p), kind="mergesort")   # stable, highest score first
    return np.asarray(y)[order]


def lift_table(y, p, n_bins=10):
    """Decile table: conversion rate, lift and cumulative gains per score decile."""
    ys = _sorted_labels(y, p)
    base_rate, total_pos, n = ys.mean(), ys.sum(), len(ys)
    rows, cum_pos, cum_n = [], 0, 0
    for i, chunk in enumerate(np.array_split(ys, n_bins), start=1):
        pos, size = int(chunk.sum()), len(chunk)
        cum_pos += pos
        cum_n += size
        rows.append({
            "decile": i, "customers": size, "subscribers": pos,
            "conversion_rate": pos / size, "lift": (pos / size) / base_rate,
            "cum_customers_pct": cum_n / n, "cum_gain_pct": cum_pos / total_pos,
            "cum_lift": (cum_pos / cum_n) / base_rate,
        })
    return pd.DataFrame(rows)


def top_decile_lift(y, p):
    return float(lift_table(y, p).loc[0, "lift"])


def calls_saved_at_recall(y, p, target_recall=config.RECALL_TARGET):
    """Share of customers you must call (best first) to catch target_recall of all
    subscribers, and the calls saved versus calling everyone."""
    ys = _sorted_labels(y, p)
    cum = np.cumsum(ys) / ys.sum()
    k = int(np.searchsorted(cum, target_recall) + 1)
    called = k / len(ys)
    return {"customers_called_pct": 100 * called, "calls_saved_pct": 100 * (1 - called)}


def evaluate(y, p, min_precision=config.PRECISION_TARGET, target_recall=config.RECALL_TARGET):
    saved = calls_saved_at_recall(y, p, target_recall)
    return {
        "ROC_AUC": roc_auc(y, p),
        "PR_AUC": pr_auc(y, p),
        f"Recall_at_precision_{int(min_precision * 100)}": recall_at_precision(y, p, min_precision),
        "Top_decile_lift": top_decile_lift(y, p),
        f"Calls_saved_pct_at_{int(target_recall * 100)}pct_recall": saved["calls_saved_pct"],
    }


# ----------------------------------------------------------------------------
# Plots (each takes {"model name": (y_true, scores)})
# ----------------------------------------------------------------------------
def plot_roc(results, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (y, p) in results.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc(y, p):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (validation)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_pr(results, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (y, p) in results.items():
        pr, rc, _ = precision_recall_curve(y, p)
        ax.plot(rc, pr, label=f"{name} (AP {pr_auc(y, p):.3f})")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves (validation)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_gains(results, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (y, p) in results.items():
        t = lift_table(y, p, n_bins=20)
        ax.plot([0] + list(t["cum_customers_pct"] * 100), [0] + list(t["cum_gain_pct"] * 100), label=name)
    ax.plot([0, 100], [0, 100], "k--", lw=1, label="Random calling")
    ax.set(xlabel="% of customers called (best first)", ylabel="% of subscribers captured",
           title="Cumulative gains (validation)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
