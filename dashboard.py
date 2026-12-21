"""Tasks 5.3 / 5.4 (owner: Dhruv) - Streamlit dashboard.

Pages (tabs):
  1 Overview            headline results of the final model
  2 Campaign simulator  choose whom to call; see calls, subscriptions and net value
  3 Segments and rules  customer segments and contact rules from Sprint 4
  4 Insights            number of calls, month, phone type, earlier campaign
  5 Ranked call list    score a customer file and download a ranked call list

Run locally:  streamlit run dashboard.py
It reads the files written by the Sprint 2-5 scripts in the outputs/ folder.
"""
from pathlib import Path

import pandas as pd
import streamlit as st

import cost_config as cc
import simulation as sim

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"

st.set_page_config(page_title="Bank campaign optimiser", layout="wide")


@st.cache_data
def load_csv(name):
    path = OUT / name
    return pd.read_csv(path) if path.exists() else None


def missing(name):
    st.info(f"File outputs/{name} was not found. Run the Sprint 2 to 5 scripts first.")


def show_image(name, caption=None):
    path = OUT / name
    if path.exists():
        st.image(str(path), caption=caption)
    else:
        missing(name)


st.title("Bank marketing campaign optimiser")
st.caption("Term-deposit telemarketing: whom to call, how often, and what it costs. "
           "Built on the UCI Bank Marketing data (Portuguese bank, 2008-2010).")

st.sidebar.header("Cost assumptions")
st.sidebar.write("The data has no costs, so these are adjustable assumptions.")
cost = st.sidebar.number_input("Cost of one call (euro)", min_value=0.5, max_value=100.0,
                               value=float(cc.CALL_COST), step=0.5)
value = st.sidebar.number_input("Value of one subscription (euro)", min_value=1.0, max_value=5000.0,
                                value=float(cc.SUBSCRIPTION_VALUE), step=5.0)
st.sidebar.write(f"A single call pays off above a {100 * cost / value:.1f}% chance of a yes.")

tab_overview, tab_sim, tab_seg, tab_ins, tab_list = st.tabs(
    ["Overview", "Campaign simulator", "Segments and rules", "Insights", "Ranked call list"])

# ----------------------------------------------------------------------------
with tab_overview:
    st.header("How well does the final model work?")
    res = load_csv("test_results.csv")
    if res is None:
        missing("test_results.csv")
    else:
        t = res.set_index("Metric")["Test"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Score on new customers (ROC-AUC)", f"{t.get('ROC_AUC', float('nan')):.3f}")
        c2.metric("Precision-recall score", f"{t.get('PR_AUC', float('nan')):.3f}")
        c3.metric("Top 10%: times better than average", f"{t.get('Top_decile_lift', float('nan')):.1f}x")
        c4.metric("Calls saved to reach 80% of yes customers",
                  f"{t.get('Calls_saved_pct_at_80pct_recall', float('nan')):.0f}%")
    rq5 = load_csv("rq5_results.csv")
    if rq5 is not None:
        r = rq5[(rq5["set"] == "test") & (rq5["target_share_of_subscribers_pct"] == 90.0)]
        if len(r):
            st.success(f"To reach 90% of all subscribers, ranked calling needs "
                       f"{100 - r.iloc[0]['calls_saved_pct']:.0f}% of the calls "
                       f"({r.iloc[0]['calls_saved_pct']:.0f}% saved) on the test data.")
    show_image("test_gains.png", "Cumulative gains on the test set")

# ----------------------------------------------------------------------------
with tab_sim:
    st.header("Campaign simulator")
    data_choice = st.radio("Data", ["Validation", "Test"], horizontal=True)
    curve = load_csv("sim_curve_val.csv" if data_choice == "Validation" else "sim_curve_test.csv")
    if curve is None:
        missing("sim_curve_val.csv / sim_curve_test.csv")
    else:
        mode = st.radio("How do you want to choose whom to call?",
                        ["Reach a target share of subscribers", "Call customers above a chance of yes",
                         "Find the most profitable cut-off"], horizontal=True)
        if mode.startswith("Reach"):
            share = st.slider("Share of all subscribers to reach (%)", 50, 100, 90, 1)
            row = sim.at_target(curve, share / 100)
        elif mode.startswith("Call customers"):
            chance = st.slider("Minimum chance of a yes (%)", 0.0, 60.0, 10.0, 0.5)
            row = sim.at_threshold(curve, chance / 100)
        else:
            row = sim.best_value_point(curve, cost, value)
        s = sim.summarise(row, curve, cost, value)

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Customers called", f"{s['customers_called']:,}", f"{s['customers_called_pct']:.0f}% of all")
        c2.metric("Calls made", f"{s['calls_made']:,}", f"{s['calls_saved_pct']:.0f}% saved", delta_color="off")
        c3.metric("Subscriptions won", f"{s['subscriptions']:,}", f"{s['subscribers_reached_pct']:.0f}% of all", delta_color="off")
        c4.metric("Net value (euro)", f"{s['net_value']:,.0f}")
        c5.metric("Gain vs calling everyone (euro)", f"{s['net_gain_vs_calling_everyone']:,.0f}")
        st.write(f"Calling only customers with at least a {100 * s['score_cutoff']:.1f}% predicted chance. "
                 f"That wins {s['extra_subscriptions_vs_random_calling']:.0f} more subscriptions than "
                 "calling customers at random with the same number of calls.")

        step = max(1, len(curve) // 200)
        chart = curve.iloc[::step][["pct_calls", "pct_subscriptions"]].copy()
        chart = chart.rename(columns={"pct_subscriptions": "Model ranking"})
        chart["Random calling"] = chart["pct_calls"]
        st.line_chart(chart.set_index("pct_calls"))
        st.caption("Horizontal axis: % of all calls made, best customers first. "
                   "Vertical axis: % of all subscriptions reached.")
    st.subheader("Calls saved for a fixed target (RQ5)")
    rq5 = load_csv("rq5_results.csv")
    if rq5 is None:
        missing("rq5_results.csv")
    else:
        st.dataframe(rq5)

# ----------------------------------------------------------------------------
with tab_seg:
    st.header("Customer segments")
    prof = load_csv("segment_profiles.csv")
    if prof is None:
        missing("segment_profiles.csv")
    else:
        st.dataframe(prof)
    show_image("segments_yes_rate.png")
    st.header("Contact rules")
    rules = load_csv("contact_rules.csv")
    if rules is None:
        missing("contact_rules.csv")
    else:
        st.dataframe(rules)

# ----------------------------------------------------------------------------
with tab_ins:
    st.header("Insights")
    show_image("contact_analysis.png", "Calls, phone type, month and weekday")
    show_image("recency_analysis.png", "Earlier campaign and time since last contact")
    for name, title in (("calls_analysis.csv", "Chance that each call succeeds"),
                        ("previous_outcome_analysis.csv", "Outcome of the earlier campaign"),
                        ("fairness_results.csv", "Fairness check by group")):
        st.subheader(title)
        d = load_csv(name)
        if d is None:
            missing(name)
        else:
            st.dataframe(d)

# ----------------------------------------------------------------------------
with tab_list:
    st.header("Ranked call list")
    st.write("Score a customer file and get a ranked call list. The file needs the same columns as "
             "bank-full.csv (semicolon separated): age, job, marital, education, default, balance, "
             "housing, loan, contact, day, month, campaign, pdays, previous, poutcome.")
    source = st.radio("Customers", ["Demo customers (500)", "Upload a file"], horizontal=True)
    raw = None
    try:
        import scoring
        if source.startswith("Demo"):
            demo_path = OUT / "demo_new_customers.csv"
            if demo_path.exists():
                raw = scoring.read_customer_file(str(demo_path))
            else:
                missing("demo_new_customers.csv")
        else:
            up = st.file_uploader("Customer file (CSV)", type=["csv"])
            if up is not None:
                raw = scoring.read_customer_file(up)
        if raw is not None:
            ranked = scoring.ranked_list(raw, call_cost=cost, subscription_value=value)
            st.subheader("Customers per tier")
            tiers = ranked.groupby(["tier", "action"]).size().reset_index(name="customers")
            st.dataframe(tiers)
            max_n = len(ranked)
            top_n = st.number_input("Show the top N customers", min_value=1, max_value=max_n,
                                    value=min(50, max_n), step=1)
            st.dataframe(ranked.head(int(top_n)))
            st.download_button("Download the full ranked list (CSV)", ranked.to_csv(index=False).encode("utf-8"),
                               "ranked_call_list.csv", "text/csv")
    except Exception as e:
        st.error(f"The file could not be scored: {e}")
