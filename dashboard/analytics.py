"""Views over the saved retention snapshot."""
import altair as alt
import pandas as pd
import streamlit as st

TIERS = ["Critical", "High", "Medium", "Low"]
COLORS = ["#B94A42", "#CF7824", "#5474B2", "#14867D"]


def filter_customers(customers):
    a, b, c = st.columns(3)
    mask = pd.Series(True, index=customers.index)
    for col, field in [(a, "Subscription Type"), (b, "Contract Length"), (c, "risk_tier")]:
        choices = TIERS if field == "risk_tier" else sorted(customers[field].dropna().unique())
        choice = col.selectbox(field.replace("_", " ").capitalize(), ["All", *choices])
        if choice != "All":
            mask &= customers[field] == choice
    selected = customers.loc[mask]
    if selected.empty:
        st.info("No matching customers. Try a broader filter.")
        st.stop()
    return selected


def overview(data):
    a, b, c = st.columns(3)
    a.metric("Customers scored", f"{len(data):,}", border=True)
    high = data.risk_tier.isin(["Critical", "High"]).sum()
    b.metric("High or critical risk", f"{high:,}", border=True)
    c.metric("Mean churn probability", f"{data.churn_probability.mean():.1%}", border=True)
    left, right = st.columns([3, 2])
    counts = data.risk_tier.value_counts().reindex(TIERS, fill_value=0)
    summary = counts.rename_axis("Risk").reset_index(name="Customers")
    summary["Share"] = summary.Customers / len(data)
    with left.container(border=True):
        st.subheader("Risk distribution")
        chart = alt.Chart(summary).mark_bar(cornerRadiusEnd=5, size=26).encode(
            y=alt.Y("Risk:N", sort=TIERS, title=None),
            x=alt.X("Customers:Q", title=None, axis=alt.Axis(format="~s")),
            color=alt.Color("Risk:N", scale=alt.Scale(domain=TIERS, range=COLORS), legend=None),
            tooltip=["Risk", alt.Tooltip("Customers", format=","), alt.Tooltip("Share", format=".2%")],
        )
        st.altair_chart(chart.properties(height=205), width="stretch")
    with right.container(border=True):
        st.subheader("Customers by tier")
        summary["Share"] = summary.Share.map("{:.3%}".format)
        st.dataframe(summary, hide_index=True, width="stretch")
        st.caption(f"{high / len(data):.1%} of this selection scored at least 60%.")
    st.subheader("Highest-priority customers")
    st.dataframe(data[["CustomerID", "risk_tier", "churn_probability", "recommended_action"]].head(10),
                 hide_index=True, width="stretch")
    st.caption("These are scores on a historical snapshot that includes training rows. Validate outcomes before outreach.")


def segments(data):
    field = st.radio("Compare by", ["Contract Length", "Subscription Type", "tenure_band"], horizontal=True)
    table = data.groupby(field, observed=True).agg(
        Customers=("CustomerID", "size"), Observed=("Churn", "mean"),
        Predicted=("churn_probability", "mean"), Mean_spend=("Total Spend", "mean"),
    ).reset_index()
    long = table.melt(id_vars=[field, "Customers"], value_vars=["Observed", "Predicted"],
                      var_name="Measure", value_name="Rate")
    chart = alt.Chart(long).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X(field + ":N", title=None, axis=alt.Axis(labelAngle=0)),
        xOffset="Measure:N",
        y=alt.Y("Rate:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1]), title="Churn"),
        color=alt.Color("Measure:N", scale=alt.Scale(range=["#173B58", "#14867D"])),
        tooltip=[field, "Measure", alt.Tooltip("Rate", format=".3%"), alt.Tooltip("Customers", format=",")],
    )
    st.altair_chart(chart.properties(height=290), width="stretch")
    st.caption("Observed is the share labeled as churned. Predicted is the mean model probability in the same group.")
    st.dataframe(table, hide_index=True, width="stretch")


def open_explanation(customer_id):
    st.session_state.lookup = int(customer_id)
    st.session_state.page = "SHAP explanations"


def retention(data):
    action = st.selectbox("Recommended intervention", ["All", *sorted(data.intervention_priority.unique())])
    if action != "All":
        data = data[data.intervention_priority == action]
    limit = st.select_slider("Outreach capacity", options=[10, 25, 50, 100, 250, 500, 1000], value=100)
    queue = data.head(limit)[["CustomerID", "risk_tier", "churn_probability", "risk_reason", "recommended_action"]]
    st.caption(f"Showing {len(queue):,} of {len(data):,} matches in priority order. Select a row to inspect it.")
    event = st.dataframe(queue, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row")
    selected = event.selection.rows
    customer_id = queue.iloc[selected[0] if selected else 0].CustomerID
    left, right = st.columns(2)
    left.button(f"Explain customer {customer_id}", on_click=open_explanation, args=(customer_id,), type="primary")
    right.download_button("Download selected queue", queue.to_csv(index=False), "retention_queue.csv", "text/csv")
