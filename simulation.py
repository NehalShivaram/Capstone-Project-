"""Tasks 5.2 and 5.6 (RQ5) - campaign simulation: threshold / target vs calls vs subscriptions.

Takes the final calibrated scorer, ranks customers (best first) and asks:
  * If the bank calls only the top customers, how many calls and subscriptions result?
  * RQ5: how many calls can be saved to reach a fixed share of the subscribers?
  * Which cut-off gives the highest net value under the cost assumptions?

'Calls' are the historical number of calls each customer actually received
(the 'campaign' column), so calls saved are real call attempts, not just customers.
The cut-off for the best net value is chosen on VALIDATION and then applied unchanged to TEST.

Run:  python simulation.py
Output: sim_curve_val.csv, sim_curve_test.csv, rq5_results.csv, profit_sensitivity.csv,
        sim_calls_vs_subscriptions.png, rq5_calls_saved.png, profit_curve.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
import cost_config as cc
import data_prep
import sprint4_common as s4


# ----------------------------------------------------------------------------
def load_scored(name):
    """Scores one split with the final scorer. name = 'val' or 'test'."""
    _, val, test = data_prep.load_splits()
    df = {"val": val, "test": test}[name]
    X, y = data_prep.get_xy(df)
    p = s4.load_final_scorer().predict_proba(X)[:, 1]
    return pd.DataFrame({"p": p, "y": y, "calls": df["campaign"].to_numpy()})


def build_curve(scored):
    """Row k = result of calling the k best-ranked customers (row 0 = nobody)."""
    order = np.argsort(-scored["p"].to_numpy(), kind="mergesort")
    p = scored["p"].to_numpy()[order]
    y = scored["y"].to_numpy()[order]
    c = scored["calls"].to_numpy()[order]
    n = len(p)
    curve = pd.DataFrame({
        "customers_called": np.arange(0, n + 1),
        "calls_made": np.concatenate([[0], np.cumsum(c)]),
        "subscriptions": np.concatenate([[0], np.cumsum(y)]),
        "score_cutoff": np.concatenate([[1.0], p]),
    })
    curve["pct_customers"] = 100 * curve["customers_called"] / n
    curve["pct_calls"] = 100 * curve["calls_made"] / curve["calls_made"].iloc[-1]
    curve["pct_subscriptions"] = 100 * curve["subscriptions"] / curve["subscriptions"].iloc[-1]
    return curve


def at_threshold(curve, t):
    """Call everyone whose predicted chance is at least t."""
    k = int((curve["score_cutoff"].to_numpy()[1:] >= t).sum())
    return curve.iloc[k]


def at_target(curve, share):
    """Fewest customers (best first) needed to reach this share of all subscribers."""
    need = int(np.ceil(share * curve["subscriptions"].iloc[-1]))
    k = int(np.searchsorted(curve["subscriptions"].to_numpy(), need, side="left"))
    return curve.iloc[min(k, len(curve) - 1)]


def best_value_point(curve, cost, value):
    net = value * curve["subscriptions"].to_numpy() - cost * curve["calls_made"].to_numpy()
    return curve.iloc[int(np.argmax(net))]


def summarise(row, curve, cost, value):
    total_subs, total_calls = curve["subscriptions"].iloc[-1], curve["calls_made"].iloc[-1]
    net = value * row["subscriptions"] - cost * row["calls_made"]
    net_all = value * total_subs - cost * total_calls
    random_subs = row["pct_calls"] / 100 * total_subs
    return {
        "customers_called": int(row["customers_called"]),
        "customers_called_pct": row["pct_customers"],
        "calls_made": int(row["calls_made"]),
        "calls_saved_pct": 100 - row["pct_calls"],
        "subscriptions": int(row["subscriptions"]),
        "subscribers_reached_pct": row["pct_subscriptions"],
        "extra_subscriptions_vs_random_calling": row["subscriptions"] - random_subs,
        "net_value": net,
        "net_value_if_calling_everyone": net_all,
        "net_gain_vs_calling_everyone": net - net_all,
        "score_cutoff": row["score_cutoff"],
    }


# ----------------------------------------------------------------------------
def main():
    curves = {}
    for name in ("val", "test"):
        curves[name] = build_curve(load_scored(name))
        curves[name].round(5).to_csv(config.OUT_DIR / f"sim_curve_{name}.csv", index=False)
        c = curves[name]
        print(f"{name}: {len(c) - 1} customers, {int(c['calls_made'].iloc[-1])} calls, "
              f"{int(c['subscriptions'].iloc[-1])} subscriptions")

    # ---- RQ5: calls saved for a fixed share of subscribers ------------------
    rows = []
    for name, c in curves.items():
        for share in cc.TARGET_SHARES:
            s = summarise(at_target(c, share), c, cc.CALL_COST, cc.SUBSCRIPTION_VALUE)
            rows.append({
                "set": "validation" if name == "val" else "test",
                "target_share_of_subscribers_pct": 100 * share,
                "customers_called_pct": s["customers_called_pct"],
                "calls_made": s["calls_made"],
                "calls_saved_pct": s["calls_saved_pct"],
                "random_calling_would_save_pct": 100 * (1 - share),
                "advantage_over_random_pp": s["calls_saved_pct"] - 100 * (1 - share),
                "subscriptions": s["subscriptions"],
            })
    rq5 = pd.DataFrame(rows)
    rq5.round(2).to_csv(config.OUT_DIR / "rq5_results.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("\nRQ5 - calls saved to reach a share of all subscribers:\n", rq5.round(1).to_string(index=False))

    # ---- net value under cost assumptions + sensitivity ----------------------
    srows = []
    for ratio in cc.VALUE_RATIOS:
        cost, value = cc.CALL_COST, ratio * cc.CALL_COST
        best_val = best_value_point(curves["val"], cost, value)
        sv = summarise(best_val, curves["val"], cost, value)
        cutoff = best_val["score_cutoff"]
        st = summarise(at_threshold(curves["test"], cutoff), curves["test"], cost, value)
        srows.append({
            "value_to_cost_ratio": ratio,
            "best_cutoff_chance_pct": 100 * cutoff,
            "val_customers_called_pct": sv["customers_called_pct"],
            "val_calls_saved_pct": sv["calls_saved_pct"],
            "val_subscribers_reached_pct": sv["subscribers_reached_pct"],
            "val_net_gain_vs_calling_everyone": sv["net_gain_vs_calling_everyone"],
            "test_customers_called_pct": st["customers_called_pct"],
            "test_calls_saved_pct": st["calls_saved_pct"],
            "test_subscribers_reached_pct": st["subscribers_reached_pct"],
            "test_net_gain_vs_calling_everyone": st["net_gain_vs_calling_everyone"],
        })
    sens = pd.DataFrame(srows)
    sens.round(2).to_csv(config.OUT_DIR / "profit_sensitivity.csv", index=False)
    print("\nBest cut-off by value/cost ratio (cut-off chosen on validation, applied to test):\n",
          sens.round(1).to_string(index=False))

    # ---- plots ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, label in (("val", "Validation"), ("test", "Test")):
        c = curves[name]
        ax.plot(c["pct_calls"], c["pct_subscriptions"], label=f"Model ranking ({label})")
    ax.plot([0, 100], [0, 100], "k--", lw=1, label="Random calling")
    ax.set(xlabel="% of calls made (best customers first)", ylabel="% of subscriptions reached",
           title="Calls versus subscriptions")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(config.OUT_DIR / "sim_calls_vs_subscriptions.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for label, g in rq5.groupby("set"):
        ax.plot(g["target_share_of_subscribers_pct"], g["calls_saved_pct"], marker="o", label=f"Model ({label})")
    ax.plot(100 * np.array(cc.TARGET_SHARES), 100 * (1 - np.array(cc.TARGET_SHARES)), "k--", lw=1,
            label="Random calling")
    ax.axhspan(30, 40, color="grey", alpha=0.15, label="Project target: 30-40% fewer calls")
    ax.set(xlabel="Target: share of all subscribers reached (%)", ylabel="Calls saved (%)",
           title="RQ5: calls saved for a fixed target")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(config.OUT_DIR / "rq5_calls_saved.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, label in (("val", "Validation"), ("test", "Test")):
        c = curves[name]
        net = cc.SUBSCRIPTION_VALUE * c["subscriptions"] - cc.CALL_COST * c["calls_made"]
        ax.plot(c["pct_customers"], net, label=label)
        b = int(np.argmax(net.to_numpy()))
        ax.plot(c["pct_customers"].iloc[b], net.iloc[b], "o", color="k")
    ax.set(xlabel="% of customers called (best first)", ylabel="Net value (euro)",
           title=f"Net value (call {cc.CALL_COST:g} euro, subscription {cc.SUBSCRIPTION_VALUE:g} euro)")
    ax.legend()
    fig.tight_layout(); fig.savefig(config.OUT_DIR / "profit_curve.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved outputs to {config.OUT_DIR}")


if __name__ == "__main__":
    main()
