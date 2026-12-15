"""Exact TreeSHAP contributions for the fitted XGBoost churn pipeline."""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from xgboost import DMatrix

from src.config.settings import EVAL_DIR, MODEL_DIR, PROJECT_ROOT

RETENTION = PROJECT_ROOT / "docs" / "retention"
OUTPUT = PROJECT_ROOT / "reports" / "explanations"


def explain(model, customers):
    inputs = customers[list(model.feature_names_in_)]
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["model"]
    data = DMatrix(preprocessor.transform(inputs))
    values = classifier.get_booster().predict(data, pred_contribs=True)
    baseline = float(values[0, -1])

    # Each one-hot indicator belongs to the same original customer field.
    numeric = preprocessor.transformers_[0][2]
    categorical = preprocessor.transformers_[1][2]
    encoder = preprocessor.named_transformers_["categorical"].named_steps["onehot"]
    contributions = pd.DataFrame(values[:, :len(numeric)], columns=numeric, index=inputs.index)
    start = len(numeric)
    for field, categories in zip(categorical, encoder.categories_):
        end = start + len(categories)
        contributions[field] = values[:, start:end].sum(axis=1)
        start = end
    if start != values.shape[1] - 1:
        raise ValueError("Unexpected encoded feature layout")

    margin = baseline + contributions.sum(axis=1).to_numpy()
    probability = model.predict_proba(inputs)[:, 1]
    if not np.allclose(1 / (1 + np.exp(-margin)), probability, atol=1e-5, rtol=0):
        raise ValueError("SHAP contributions do not match model probabilities")
    return baseline, contributions, probability


def waterfall_steps(row, baseline, limit=8):
    ordered = row.sort_values(key=abs, ascending=False)
    shown = ordered.head(limit).copy()
    if len(ordered) > limit:
        shown.loc["Other features"] = ordered.iloc[limit:].sum()
    return pd.DataFrame({
        "start": baseline + shown.cumsum() - shown,
        "change": shown,
        "end": baseline + shown.cumsum(),
    })


def summary_plot(importance):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9, 6), layout="constrained")
    ax = fig.subplots()
    ax.barh(importance.index, importance.values, color="#18786f")
    ax.invert_yaxis()
    ax.set_title("Average impact on churn score", loc="left")
    ax.set_xlabel("Mean absolute SHAP value (log-odds)")
    return fig


def waterfall_plot(steps):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 6), layout="constrained")
    ax = fig.subplots()
    for i, (name, step) in enumerate(steps.iterrows()):
        color = "#bc4939" if step.change > 0 else "#127b77"
        ax.barh(i, step.change, left=step.start, color=color, height=.65)
        if i < len(steps) - 1:
            ax.vlines(step.end, i + .325, i + .675, color="gray", linestyles="dotted")
    labels = [f"{name}  {value:+.2f}" for name, value in steps.change.items()]
    ax.set_yticks(range(len(steps)), labels)
    ax.invert_yaxis()
    ax.axvline(steps.start.iloc[0], color="#697788", linestyle="--")
    ax.axvline(steps.end.iloc[-1], color="#142d49")
    ax.set_title(f"Customer score    {steps.start.iloc[0]:.2f} baseline to {steps.end.iloc[-1]:.2f} final", loc="left")
    ax.set_xlabel("Churn log-odds     •     Red increases risk     •     Teal decreases risk")
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--customer-id", type=int)
    args = parser.parse_args()
    champion = (EVAL_DIR / "champion_model.txt").read_text().splitlines()[0].strip()
    if champion != "xgboost":
        parser.error("This report requires an XGBoost champion.")
    model = joblib.load(MODEL_DIR / "xgboost.joblib")
    customers = pd.read_csv(RETENTION / "customer_retention_priorities.csv")
    sample = customers.sample(n=min(2000, len(customers)), random_state=42)
    if args.customer_id is None:
        # A borderline example shows both upward and downward contributions.
        customer = customers.loc[[(customers.churn_probability - .5).abs().idxmin()]]
    else:
        customer = customers[customers.CustomerID == args.customer_id]
    if len(customer) != 1:
        parser.error("Expected exactly one matching customer ID.")

    baseline, contributions, probabilities = explain(model, sample)
    _, local, prediction = explain(model, customer)
    if not np.allclose(probabilities, sample.churn_probability, atol=1e-5, rtol=0) or not np.isclose(
        prediction[0], customer.churn_probability.iloc[0], atol=1e-5, rtol=0
    ):
        raise ValueError("Saved scores differ from the model. Regenerate retention outputs.")
    importance = contributions.abs().mean().sort_values(ascending=False)
    steps = waterfall_steps(local.iloc[0], baseline)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    importance.to_csv(OUTPUT / "global.csv", index_label="feature", header=["mean_absolute_shap"])
    local.iloc[0].to_csv(OUTPUT / "customer.csv", index_label="feature", header=["shap_log_odds"])
    metadata = {
        "model": champion, "sample_rows": len(sample), "seed": 42,
        "customer_id": int(customer.CustomerID.iloc[0]),
        "baseline_log_odds": baseline, "churn_probability": float(prediction[0]),
    }
    (OUTPUT / "metadata.json").write_text(json.dumps(metadata, indent=2))
    summary_plot(importance).savefig(OUTPUT / "summary.png", dpi=150)
    waterfall_plot(steps).savefig(OUTPUT / "waterfall.png", dpi=150)
    print(metadata)
    print(importance.head())


if __name__ == "__main__":
    main()
