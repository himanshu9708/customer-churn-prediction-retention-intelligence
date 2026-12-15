"""Single and batch scoring with the same schema and model as FastAPI."""
import pandas as pd
import streamlit as st
from pydantic import ValidationError

from api.routes.predictions import get_model, predict_rows
from api.schemas import PredictionRequest
from src.data.validation import CATEGORIES

SAMPLE = {
    "age": 30, "gender": "Female", "tenure": 39, "usage_frequency": 14,
    "support_calls": 5, "payment_delay": 18, "subscription_type": "Standard",
    "contract_length": "Annual", "total_spend": 932.0, "last_interaction": 17,
}


def single(model):
    with st.form("customer"):
        left, right = st.columns(2)
        data = {}
        for i, (field, default) in enumerate(SAMPLE.items()):
            col = left if i % 2 == 0 else right
            title = field.replace("_", " ").title()
            if title in CATEGORIES:
                options = CATEGORIES[title]
                data[field] = col.selectbox(title, options, index=options.index(default))
            else:
                data[field] = col.number_input(title, value=default, min_value=type(default)(0),
                                               max_value=120 if field == "age" else None)
        submitted = st.form_submit_button("Predict churn", type="primary")

    if submitted:
        result = predict_rows(model, [PredictionRequest(**data)])[0]
        a, b = st.columns(2)
        a.metric("Churn probability", f"{result.churn_probability:.2%}", border=True)
        b.metric("Risk tier", result.risk_tier, border=True)
        st.subheader("Suggested outreach")
        st.write(result.recommended_action.capitalize())
        st.caption("Rule-based signals · " + result.risk_reason)


def read_customers(file):
    frame = pd.read_csv(file, nrows=101)
    if not 1 <= len(frame) <= 100:
        raise ValueError("Supply between 1 and 100 customer rows.")
    frame.columns = [name.strip().lower().replace(" ", "_") for name in frame.columns]
    if not frame.columns.is_unique or set(frame.columns) != set(SAMPLE):
        raise ValueError("Match the ten template columns. Remove IDs and churn labels.")
    customers = []
    for number, row in enumerate(frame.to_dict("records"), start=1):
        for field, default in SAMPLE.items():
            value = row[field]
            if isinstance(default, int) and isinstance(value, float) and value.is_integer():
                row[field] = int(value)
        try:
            customers.append(PredictionRequest(**row))
        except ValidationError as error:
            issue = error.errors()[0]
            raise ValueError(f"Customer {number}, {issue['loc'][0]} — {issue['msg']}") from error
    return customers


def batch(model):
    st.write("Score up to 100 customers at once. Results follow the uploaded row order.")
    st.download_button("Download CSV template", pd.DataFrame([SAMPLE]).to_csv(index=False),
                       "customer_template.csv", "text/csv")
    file = st.file_uploader("Customer CSV · maximum 1 MB", type=["csv"])
    if file is None:
        return
    if file.size > 1_000_000:
        st.error("Choose a CSV smaller than 1 MB.")
        return
    try:
        customers = read_customers(file)
    except ValueError as error:
        st.error(str(error))
        return
    results = predict_rows(model, customers)
    output = pd.DataFrame([result.model_dump() for result in results])
    output.insert(0, "customer_row", range(1, len(results) + 1))
    st.success(f"Scored {len(output)} customers.")
    st.dataframe(output, hide_index=True, width="stretch")
    st.download_button("Download predictions", output.to_csv(index=False),
                       "predictions.csv", "text/csv", type="primary")


def scoring_page(is_batch):
    name, model = get_model()
    st.caption(f"Local model · {name} · Input records are not saved to disk.")
    if is_batch:
        batch(model)
    else:
        single(model)
