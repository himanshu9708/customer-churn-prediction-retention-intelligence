"""Streamlit entry point. Run from the project root."""
from pathlib import Path
import sys

import pandas as pd
import streamlit as st
from fastapi import HTTPException

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.analytics import filter_customers, overview, retention, segments
from dashboard.explanations import show_explanations
from dashboard.operations import monitoring, performance
from dashboard.scoring import scoring_page

st.set_page_config(page_title="Retention intelligence", page_icon=":material/insights:", layout="wide")
pages = ["Overview", "Customer analytics", "Single prediction", "Batch prediction",
         "Retention queue", "Model performance", "SHAP explanations", "API monitoring"]


@st.cache_resource(max_entries=1)
def load_snapshot(path, modified):
    # Shared across reruns. Views should only read this frame.
    return pd.read_csv(path)


with st.sidebar:
    st.header(":material/insights: Retention")
    st.caption("CUSTOMER INTELLIGENCE")
    st.divider()
    page = st.radio("Workspace", pages, key="page", label_visibility="collapsed")
    st.divider()
    st.caption("Historical customer data · Local workspace")

st.caption(f"RETENTION INTELLIGENCE   /   {pages.index(page) + 1:02d}")
st.title(page)

try:
    if page in ["Single prediction", "Batch prediction"]:
        scoring_page(page == "Batch prediction")
    elif page == "Model performance":
        performance()
    elif page == "API monitoring":
        monitoring()
    else:
        path = ROOT / "docs/retention/customer_retention_priorities.csv"
        customers = load_snapshot(path, path.stat().st_mtime_ns)
        if page == "SHAP explanations":
            show_explanations(customers)
        else:
            selected = filter_customers(customers)
            if page == "Overview":
                overview(selected)
            elif page == "Customer analytics":
                segments(selected)
            else:
                retention(selected)
except FileNotFoundError:
    st.warning("This view needs generated reports. Run the pipeline from the project root.")
except HTTPException:
    st.warning("The prediction model is unavailable. Check the trained model and champion file.")
except (ValueError, KeyError) as error:
    st.warning(f"Unable to display this view. {error}")
