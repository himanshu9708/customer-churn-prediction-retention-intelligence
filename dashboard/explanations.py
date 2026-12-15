import joblib
import numpy as np
import streamlit as st

from src.config.settings import PROJECT_ROOT as ROOT
from src.explainability.shap_analysis import explain, summary_plot, waterfall_plot, waterfall_steps


@st.cache_resource
def load_model(path, modified):
    return joblib.load(path)


@st.cache_data
def sample_importance(_model, sample, modified):
    _, values, probabilities = explain(_model, sample)
    if not np.allclose(probabilities, sample.churn_probability, atol=1e-5, rtol=0):
        raise ValueError("The scores are outdated. Regenerate the retention report.")
    return values.abs().mean().sort_values(ascending=False)


def show_explanations(customers):
    st.subheader("What influenced the model?")
    champion = ROOT / "docs/model_evaluation/champion_model.txt"
    path = ROOT / "models/xgboost.joblib"
    if not path.exists() or not champion.exists() or champion.read_text().splitlines()[:1] != ["xgboost"]:
        st.info("Explanations require a trained XGBoost champion.")
        return
    if "CustomerID" not in customers or customers.empty:
        st.info("Customer IDs are required for individual explanations.")
        return
    modified = path.stat().st_mtime_ns
    model = load_model(path, modified)
    sample = customers.sample(n=min(2000, len(customers)), random_state=42)
    importance = sample_importance(model, sample, modified)
    with st.expander("Overall feature importance"):
        st.caption(f"Average absolute impact across {len(sample):,} randomly sampled customers.")
        st.pyplot(summary_plot(importance))

    default = customers.loc[(customers.churn_probability - .5).abs().idxmin(), "CustomerID"]
    selected = st.number_input("Customer ID", value=int(st.session_state.get("lookup", default)), step=1)
    customer = customers[customers.CustomerID == selected]
    if len(customer) != 1:
        st.warning("Enter an ID matching exactly one customer.")
        return
    base, values, probabilities = explain(model, customer)
    if not np.isclose(probabilities[0], customer.churn_probability.iloc[0], atol=1e-5, rtol=0):
        st.warning("The saved score differs from the model. Regenerate the retention report.")
        return
    st.write(f"Predicted churn probability **{probabilities[0]:.2%}**")
    st.caption("The dashed line marks the baseline. Each bar shifts the score toward the final solid line. "
               "Contributions are in log-odds and describe model behavior. They do not establish causes.")
    st.pyplot(waterfall_plot(waterfall_steps(values.iloc[0], base)))
    with st.expander("All feature contributions"):
        table = values.iloc[0].sort_values(key=abs, ascending=False).rename("SHAP log-odds").to_frame()
        table["Input value"] = customer.iloc[0][table.index].astype(str)
        st.dataframe(table, width="stretch")
    st.write("**Rule-based recommendation**", customer.recommended_action.iloc[0])

