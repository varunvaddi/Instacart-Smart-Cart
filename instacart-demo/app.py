"""Smart Cart: retail customer analytics on the public Instacart dataset."""
import ast
import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.stats import chisquare, norm

st.set_page_config(page_title="Smart Cart | Customer Intelligence", page_icon="🛒", layout="wide")

BASE_DIR = Path(__file__).parent
ACCENT = "#0F6E56"

# Next Best Action policy: segment -> (objective, action, channel, primary KPI)
PLAYBOOK = {
    "CHAMPIONS": ("Retain", "Early access and loyalty perks, no blanket discount", "App push", "Retention rate"),
    "LOYAL": ("Grow basket", "Cross-sell complementary items", "Email + app", "Units per transaction"),
    "PROMISING": ("Build habit", "Second and third trip nudges", "Email", "Purchase frequency"),
    "POTENTIAL": ("Grow frequency", "Personalized buy-again reminders", "App push", "Trips per month"),
    "NEED_ATTENTION": ("Re-engage", "Favorites reminder with light incentive", "Email", "Reactivation rate"),
    "AT_RISK": ("Win back", "Targeted offer on favorite category", "Email + SMS", "Reactivation rate"),
    "HIBERNATING": ("Win back", "Time-boxed lapsed-shopper offer", "Email", "Reactivation rate"),
}


@st.cache_data
def load_data():
    users = pd.read_csv(BASE_DIR / "sample_users.csv")
    recs = pd.read_csv(BASE_DIR / "reorder_recommendations.csv")
    rules = pd.read_csv(BASE_DIR / "association_rules.csv")
    metrics = pd.read_csv(BASE_DIR / "model_metrics.csv")
    # Spark exports probability as "[p_no_reorder, p_reorder]"
    recs["propensity"] = recs["probability"].map(lambda s: ast.literal_eval(s)[1])
    duplicates = int(recs.duplicated(["user_id", "product_id"]).sum())
    recs = recs.sort_values("propensity", ascending=False).drop_duplicates(["user_id", "product_id"])
    return users, recs, rules, metrics, duplicates


def lapse_flag(df, min_orders=10, cadence_multiple=2.0):
    """Same business rule used to label churn in the training notebook (defaults)."""
    cadence = df["avg_days_between_orders"].fillna(30)
    return (df["total_orders"] < min_orders) | (df["recency_days"] > cadence * cadence_multiple)


def bar(df, x, y, title):
    fig = px.bar(df, x=x, y=y, orientation="h", title=title, text_auto=True,
                 color_discrete_sequence=[ACCENT])
    fig.update_layout(height=340, margin=dict(l=0, r=0, t=40, b=0), xaxis_title=None,
                      yaxis_title=None, yaxis_categoryorder="total ascending")
    return fig


users, recs, rules, metrics, duplicate_rows = load_data()
users["lapse_flag"] = lapse_flag(users)


# ---------------------------------------------------------------- Overview
def overview():
    st.title("Executive Overview")
    st.caption(f"Customer health scorecard · sample of {len(users):,} shoppers · public Instacart data")

    c = st.columns(4)
    c[0].metric("Shoppers in sample", f"{len(users):,}", border=True)
    c[1].metric("Units per transaction (UPT)", f"{users.avg_basket_size.mean():.1f}", border=True,
                help="Average items per order, averaged across shoppers")
    c[2].metric("Reorder rate", f"{users.user_reorder_ratio.mean():.0%}", border=True,
                help="Share of purchased items that were repeat purchases")
    c[3].metric("Lapse-risk flag rate", f"{users.lapse_flag.mean():.0%}", border=True,
                help="Fewer than 10 orders, or overdue by 2x their usual order cadence")

    seg = (users.groupby("rfm_segment")
           .agg(shoppers=("user_id", "size"), units=("total_items_ever_ordered", "sum"),
                lapse_rate=("lapse_flag", "mean"))
           .reset_index())
    seg["unit_share"] = seg.units / seg.units.sum()

    left, right = st.columns(2)
    left.plotly_chart(bar(seg, "shoppers", "rfm_segment", "Shoppers by RFM segment"), width="stretch")
    right.plotly_chart(bar(seg, "units", "rfm_segment", "Unit volume by RFM segment"), width="stretch")

    st.subheader("Next Best Action playbook")
    plan = seg[["rfm_segment", "shoppers", "unit_share", "lapse_rate"]].copy()
    cols = ["Objective", "Recommended action", "Channel", "Primary KPI"]
    plan[cols] = [list(PLAYBOOK.get(s, ("Review", "Standard CRM", "Email", "Retention rate")))
                  for s in plan.rfm_segment]
    st.dataframe(plan.sort_values("unit_share", ascending=False), hide_index=True, width="stretch",
                 column_config={
                     "rfm_segment": "Segment", "shoppers": "Shoppers",
                     "unit_share": st.column_config.NumberColumn("Unit share", format="percent"),
                     "lapse_rate": st.column_config.NumberColumn("Lapse-risk rate", format="percent")})

    st.subheader("Win-back priority list")
    st.caption("Flagged shoppers, ranked by historical unit volume: the most to lose comes first.")
    queue = (users[users.lapse_flag].sort_values("total_items_ever_ordered", ascending=False)
             [["user_id", "rfm_segment", "total_items_ever_ordered", "recency_days",
               "avg_days_between_orders", "favorite_department"]])
    st.dataframe(queue.head(15), hide_index=True, width="stretch", column_config={
        "user_id": "Shopper ID", "rfm_segment": "Segment", "total_items_ever_ordered": "Lifetime units",
        "recency_days": "Days since last order",
        "avg_days_between_orders": st.column_config.NumberColumn("Usual cadence (days)", format="%.1f"),
        "favorite_department": "Top department"})
    st.download_button("Export campaign audience (CSV)", queue.to_csv(index=False),
                       "winback_audience.csv", "text/csv")


# ---------------------------------------------------------------- Customer 360
def customer_360():
    st.title("Customer 360")
    with_recs = set(recs.user_id)
    counts = recs.user_id.value_counts()
    ordered = sorted(users.user_id, key=lambda u: (-counts.get(u, 0), u))
    uid = st.selectbox("Shopper ID", ordered,
                       format_func=lambda u: f"{u}" + ("" if u in with_recs else " (no model scores)"))
    u = users.set_index("user_id").loc[uid]
    objective, action, channel, kpi = PLAYBOOK.get(u.rfm_segment, ("Review", "Standard CRM", "Email", "Retention"))

    c = st.columns(4)
    c[0].metric("RFM segment", u.rfm_segment.replace("_", " ").title(), border=True)
    c[1].metric("Lifetime orders", f"{u.total_orders:,}", border=True)
    c[2].metric("Units per transaction", f"{u.avg_basket_size:.1f}", border=True)
    c[3].metric("Reorder rate", f"{u.user_reorder_ratio:.0%}", border=True)

    bars = st.columns(3)
    for col, name in zip(bars, ["Recency", "Frequency", "Monetary"]):
        score = int(u[f"rfm_{name.lower()}_score"])
        col.progress(score / 5, text=f"{name} score: {score}/5")

    st.info(f"**Next Best Action · {objective}:** {action}  \nChannel: {channel} · KPI: {kpi}")
    if u.lapse_flag:
        reasons = []
        if u.total_orders < 10:
            reasons.append(f"only {u.total_orders} orders so far")
        if u.recency_days > u.avg_days_between_orders * 2:
            reasons.append(f"{u.recency_days:.0f} days since the last order against a usual "
                           f"{u.avg_days_between_orders:.0f}")
        st.warning("Lapse-risk flag: " + " and ".join(reasons) + ".")

    mine = recs[recs.user_id == uid].head(10)
    left, right = st.columns(2)
    with left:
        st.subheader("Buy Again")
        st.caption("Reorder propensity from the trained model (holdout scoring)")
        if mine.empty:
            st.write(f"No scores for this shopper. Cold-start fallback: merchandise "
                     f"**{u.favorite_aisle}** ({u.favorite_department}).")
        else:
            st.dataframe(mine[["product_name", "propensity"]], hide_index=True, width="stretch",
                         column_config={"product_name": "Product",
                                        "propensity": st.column_config.ProgressColumn(
                                            "Propensity", min_value=0, max_value=1, format="percent")})
    with right:
        st.subheader("Cross-sell")
        matched = rules[rules.product_a_id.isin(mine.product_id)
                        & ~rules.product_b_id.isin(mine.product_id)].nlargest(5, "lift")
        if matched.empty:
            st.caption("No affinity rule matches these items. Showing chain-wide top affinities.")
            matched = rules.nlargest(5, "lift")
        else:
            st.caption("Affinity rules triggered by this shopper's likely reorders")
        for r in matched.itertuples():
            st.markdown(f"**{r.product_b}**  \n:gray[pairs with {r.product_a} · "
                        f"{r.confidence_a_to_b:.0%} confidence · {r.lift:.1f}x lift]")

    segment_favorites(u.rfm_segment)
    campaign_preview(u, mine, matched)


def segment_favorites(segment):
    peers = users[users.rfm_segment == segment]
    st.subheader(f"Popular in {segment.replace('_', ' ').title()}")
    st.caption(f"Share of the {len(peers)} sampled shopper(s) in this segment whose favorite it is")
    if len(peers) < 5:
        st.caption("Too few shoppers to treat this as a segment trend.")
    for col, field, label in zip(st.columns(2), ["favorite_department", "favorite_aisle"],
                                 ["Department", "Aisle"]):
        top = peers[field].value_counts(normalize=True).head(5).rename_axis(label).reset_index(name="Share")
        col.dataframe(top, hide_index=True, width="stretch",
                      column_config={"Share": st.column_config.NumberColumn(format="percent")})


def campaign_preview(u, mine, matched):
    st.subheader("Campaign Preview")
    left, right = st.columns([1, 2])
    kind = left.selectbox("Campaign type", ["Personalized Recommendations", "Churn Prevention",
                                            "Bundle Offer", "Win-Back"])
    send = left.selectbox("Send time", ["Morning (8-10 AM)", "Lunch (12-2 PM)", "Evening (6-8 PM)"])
    left.caption("Offer values are illustrative. Nothing is sent.")

    items = mine.product_name.head(3).tolist() or [f"Your {u.favorite_aisle} favorites"]
    picks = "\n".join(f"- {i}" for i in items)
    pair = matched.iloc[0]
    subject, body, button = {
        "Personalized Recommendations": (
            "Your weekly picks",
            f"Based on your {u.total_orders} orders, these may be due for a restock:\n\n{picks}",
            "Shop now"),
        "Churn Prevention": (
            "We saved your favorites: 25% off",
            f"It has been {u.recency_days:.0f} days since your last order. "
            f"Take 25% off your favorites:\n\n{picks}",
            "Claim offer"),
        "Bundle Offer": (
            "Better together: 15% off the pair",
            f"- {pair.product_a}\n- {pair.product_b}\n\n"
            f"{pair.confidence_a_to_b:.0%} of baskets with the first item also include the second.",
            "Add bundle"),
        "Win-Back": (
            "Come back for 30% off",
            f"Fresh deals in {u.favorite_department}, including {u.favorite_aisle}. "
            "Offer ends in 48 hours.",
            "Come back"),
    }[kind]

    with right.container(border=True):
        st.markdown(f"**Subject:** {subject}")
        st.caption(f"Scheduled: {send}")
        st.markdown(body)
        st.button(button, type="primary", disabled=True)


# ---------------------------------------------------------------- Basket affinity
def affinity():
    st.title("Basket Affinity")
    st.caption("Market basket analysis for adjacency, bundling and promo planning")
    c = st.columns(3)
    min_lift = c[0].slider("Minimum lift", 1.0, 20.0, 2.0, 0.5)
    min_conf = c[1].slider("Minimum confidence", 0.0, 0.6, 0.2, 0.05)
    query = c[2].text_input("Product contains", placeholder="e.g. yogurt")

    view = rules[(rules.lift >= min_lift) & (rules.confidence_a_to_b >= min_conf)]
    if query:
        view = view[view.product_a.str.contains(query, case=False, regex=False)
                    | view.product_b.str.contains(query, case=False, regex=False)]
    st.metric("Rules in view", f"{len(view):,}")
    st.dataframe(view.sort_values("pair_count", ascending=False)
                 [["product_a", "product_b", "pair_count", "support", "confidence_a_to_b", "lift"]],
                 hide_index=True, width="stretch", column_config={
                     "product_a": "Anchor item", "product_b": "Attach item",
                     "pair_count": "Baskets together",
                     "support": st.column_config.NumberColumn("Support", format="percent"),
                     "confidence_a_to_b": st.column_config.ProgressColumn(
                         "Confidence", min_value=0, max_value=1, format="percent"),
                     "lift": st.column_config.NumberColumn("Lift", format="%.1fx")})
    st.info("Very high lift is often flavor variety within one brand line, which suggests a "
            "mix-and-match promo rather than a new cross-category adjacency. Test before changing a planogram.")


# ---------------------------------------------------------------- Scenario planner
def planner():
    st.title("Retention Scenario Planner")
    st.caption("The dataset has no prices or costs, so every dollar figure below comes from your assumptions.")

    st.subheader("1. Targeting rule")
    c = st.columns(2)
    min_orders = c[0].slider("Flag shoppers with fewer than this many orders", 2, 20, 10)
    multiple = c[1].slider("Or overdue by this multiple of their cadence", 1.0, 4.0, 2.0, 0.25)
    rate = float(lapse_flag(users, min_orders, multiple).mean())
    st.metric("Share of sample targeted", f"{rate:.0%}")

    st.subheader("2. Unit economics (assumptions)")
    c = st.columns(3)
    base = c[0].number_input("Shopper base", 1_000, 10_000_000, 100_000, 10_000)
    basket = c[0].number_input("Average basket ($)", 10.0, 500.0, 60.0, 5.0)
    margin = c[1].slider("Gross margin rate", 5, 50, 25) / 100
    orders = c[1].slider("Orders per year if retained", 1, 60, 12)
    save = c[2].slider("Incremental save rate vs. holdout", 0.0, 15.0, 3.0, 0.5) / 100
    offer = c[2].number_input("Offer cost per targeted shopper ($)", 0.0, 50.0, 2.0, 0.5)
    fixed = st.number_input("Fixed program cost per year ($)", 0, 5_000_000, 50_000, 5_000)

    def outcome(save_rate):
        targeted = base * rate
        gm = targeted * save_rate * basket * orders * margin
        cost = targeted * offer + fixed
        return targeted, gm, cost, gm - cost

    targeted, gm, cost, net = outcome(save)
    st.subheader("3. Annual impact")
    c = st.columns(4)
    c[0].metric("Targeted shoppers", f"{targeted:,.0f}", border=True)
    c[1].metric("Incremental gross margin", f"${gm:,.0f}", border=True)
    c[2].metric("Program cost", f"${cost:,.0f}", border=True)
    c[3].metric("ROI", f"{net / cost:.0%}" if cost else "n/a", border=True)
    per_shopper = targeted * basket * orders * margin
    if per_shopper:
        st.write(f"**Break-even save rate: {cost / per_shopper:.2%}.** A holdout test has to beat this.")
    sens = pd.DataFrame([{"Scenario": n, "Save rate": f"{s:.1%}", "Net margin ($)": round(outcome(s)[3])}
                         for n, s in [("Downside", save * 0.5), ("Plan", save), ("Upside", save * 1.5)]])
    st.dataframe(sens, hide_index=True, width="stretch")


# ---------------------------------------------------------------- Experiment designer
def experiment():
    st.title("Experiment Designer")
    st.caption("Two-sided, two-proportion A/B test with a 50/50 split")
    c = st.columns(3)
    p1 = c[0].number_input("Baseline conversion (%)", 0.5, 60.0, 3.0, 0.1) / 100
    mde = c[0].number_input("Minimum detectable effect, relative (%)", 1, 100, 20) / 100
    alpha = 1 - c[1].selectbox("Confidence level", [90, 95, 99], index=1) / 100
    power = c[1].selectbox("Statistical power", [80, 90, 95]) / 100
    traffic = c[2].number_input("Eligible shoppers per day", 100, 1_000_000, 2_000, 100)

    p2 = p1 * (1 + mde)
    if p2 >= 1:
        st.error("Baseline plus effect must stay below 100%.")
        return
    n = math.ceil((norm.ppf(1 - alpha / 2) + norm.ppf(power)) ** 2
                  * (p1 * (1 - p1) + p2 * (1 - p2)) / (p2 - p1) ** 2)
    days = math.ceil(2 * n / traffic)
    weeks = max(2, math.ceil(days / 7))
    m = st.columns(3)
    m[0].metric("Sample per arm", f"{n:,}", border=True)
    m[1].metric("Total sample", f"{2 * n:,}", border=True)
    m[2].metric("Recommended runtime", f"{weeks} weeks", border=True,
                help="Whole weeks, minimum two, to cover day-of-week shopping patterns")

    st.subheader("Sample ratio mismatch (SRM) check")
    a, b = st.columns(2)
    na = a.number_input("Observed shoppers in control", 0, value=10_000)
    nb = b.number_input("Observed shoppers in treatment", 0, value=10_000)
    if na + nb:
        p = chisquare([na, nb]).pvalue
        if p < 0.001:
            st.error(f"SRM detected (p = {p:.2g}). Fix assignment before reading results.")
        else:
            st.success(f"No SRM detected (p = {p:.2g}).")

    plan = f"""# Test plan: personalized reorder recommendations
- Control: current experience. Treatment: model-ranked Buy Again
- Primary metric: conversion, baseline {p1:.2%}, target {p2:.2%}
- Guardrails: gross margin per shopper, units per transaction, unsubscribe rate
- Confidence {1 - alpha:.0%}, power {power:.0%}, {n:,} shoppers per arm
- Runtime: {weeks} weeks. No early stopping on interim p-values
- Ship if the primary metric is significantly positive and no guardrail degrades
"""
    st.download_button("Download test plan", plan, "ab_test_plan.md", "text/markdown")


# ---------------------------------------------------------------- Governance
def governance():
    st.title("Model Governance")
    st.subheader("Offline evaluation scorecard")
    st.dataframe(metrics, hide_index=True, width="stretch",
                 column_config={"Value": st.column_config.NumberColumn(format="%.3f")})

    st.subheader("Known limitations")
    st.markdown("""
- **Churn label is rule-derived** (order count and cadence), not an observed cancellation.
- **LTV is measured in units** (orders × basket size), not dollars. Its inputs are closely related
  to the target, so read the R² with caution. It is not used for decisions in this app.
- **Reorder scores are a holdout export**, not live inference.
""")

    st.subheader("Data quality checks")
    scored = recs.user_id.isin(users.user_id)
    checks = [
        ("Unique shopper IDs", users.user_id.is_unique, f"{len(users):,} rows"),
        ("No missing segment or basket size",
         not users[["rfm_segment", "avg_basket_size"]].isna().any().any(), "Completeness"),
        ("Propensity within 0 to 1", recs.propensity.between(0, 1).all(), "Validity"),
        ("No duplicate recommendation rows in source", duplicate_rows == 0,
         f"{duplicate_rows} duplicates removed at load"),
        ("Every sampled shopper has scores", set(users.user_id) <= set(recs.user_id),
         f"{recs[scored].user_id.nunique()} of {len(users)} covered"),
    ]
    st.dataframe(pd.DataFrame([(n, "Pass" if ok else "Warn", d) for n, ok, d in checks],
                              columns=["Check", "Status", "Detail"]), hide_index=True, width="stretch")

    st.subheader("Production monitoring plan (not live)")
    st.table(pd.DataFrame([
        ("Feature drift", "Population Stability Index (PSI)", "Above 0.2: investigate"),
        ("Model quality", "AUC on matured labels", "Drop of 0.03 or more: retrain review"),
        ("Data freshness", "Hours since last feature refresh", "Above 24: alert"),
        ("Business outcome", "Incremental lift vs. always-on holdout", "Not significant: pause"),
    ], columns=["Signal", "Measure", "Threshold"]))


page = st.navigation([
    st.Page(overview, title="Executive Overview", icon=":material/dashboard:", default=True),
    st.Page(customer_360, title="Customer 360", icon=":material/person_search:"),
    st.Page(affinity, title="Basket Affinity", icon=":material/shopping_basket:"),
    st.Page(planner, title="Scenario Planner", icon=":material/payments:"),
    st.Page(experiment, title="Experiment Designer", icon=":material/science:"),
    st.Page(governance, title="Model Governance", icon=":material/verified:"),
])
st.sidebar.caption("Personal portfolio project by Varun Vaddi on the public Instacart dataset. "
                   "Not affiliated with any retailer.")
st.sidebar.markdown("[GitHub](https://github.com/varunvaddi) · [LinkedIn](https://linkedin.com/in/varunvaddi)")
page.run()
