import json
import os

import httpx
import pandas as pd
import streamlit as st

from src.config.settings import API_KEY, EVAL_DIR


def performance():
    scores = pd.read_csv(EVAL_DIR / "evaluation_comparison.csv")
    champion = (EVAL_DIR / "champion_model.txt").read_text().splitlines()[0]
    st.caption(f"Active model · {champion}   /   Historical 20% holdout")
    st.dataframe(scores[["model", "roc_auc", "pr_auc", "precision_at_0_50",
                         "recall_at_0_50", "f1_at_0_50"]], hide_index=True, width="stretch")
    name = st.selectbox("Inspect model", scores.model.tolist())
    row = scores[scores.model == name].iloc[0]
    matrix = json.loads(row.confusion_matrix_at_0_50)
    a, b = st.columns(2)
    a.subheader("Confusion matrix at 50%")
    a.dataframe(pd.DataFrame(matrix, index=["Stayed", "Churned"],
                             columns=["Predicted stay", "Predicted churn"]), width="stretch")
    a.caption("Rows show actual outcomes. Columns show model decisions.")
    b.subheader("Threshold comparison")
    thresholds = pd.read_csv(EVAL_DIR / f"{name}_thresholds.csv")
    b.line_chart(thresholds, x="threshold", y=["precision", "recall", "f1"], height=230)
    st.info("The supplied data has strong label patterns. Independent customer outcomes are needed to assess real-world performance.")


def monitoring():
    host = "api" if os.getenv("CHURN_API_HOST") == "api" else "127.0.0.1"
    st.button("Refresh status")
    st.caption("Current API worker only. Counts restart with the server and exclude local dashboard scoring.")
    try:
        with httpx.Client(base_url=f"http://{host}:8000", timeout=3, trust_env=False) as client:
            ready = client.get("/ready")
            if ready.status_code != 200:
                st.warning("API reached. Check the configured key and model files before scoring.")
                return
            if not API_KEY:
                st.warning("Set API_KEY in .env and restart Streamlit to see metrics.")
                return
            response = client.get("/metrics", headers={"X-API-Key": API_KEY})
            if response.status_code == 401:
                st.warning("The dashboard key does not match the API key.")
                return
            if response.status_code == 429:
                st.warning("Request limit reached. Wait until the next minute.")
                return
            response.raise_for_status()
            metrics = response.json()
        st.success("API ready")
        for cols, fields in [
            (st.columns(3), ["requests", "customers_scored", "mean_duration_ms"]),
            (st.columns(2), ["server_errors", "rate_limited"]),
        ]:
            for col, field in zip(cols, fields):
                col.metric(field.replace("_", " ").capitalize(), f"{metrics[field]:,}", border=True)
    except (httpx.HTTPError, ValueError, KeyError):
        st.info("API metrics unavailable. Start the API locally, then refresh.")
        st.code("uvicorn api.main:app --port 8000", language="bash")
