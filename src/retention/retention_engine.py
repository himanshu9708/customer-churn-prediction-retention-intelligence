"""Phase 9: convert churn probabilities into retention intelligence."""
import json
import joblib
import pandas as pd

from src.retention.recommendations import RISK_THRESHOLDS, recommendation, risk_tier
from src.config.settings import CLEANED_PATH, FEATURES_PATH, MODEL_DIR, EVAL_DIR, PROJECT_ROOT
OUTPUT_DIR = PROJECT_ROOT / "docs" / "retention"

def intervention(row):
    payload = {
        "support_calls": row["Support Calls"],
        "payment_delay": row["Payment Delay"],
        "contract_length": row["Contract Length"],
        "usage_frequency": row["Usage Frequency"],
        "tenure": row["Tenure"],
    }
    reason, action = recommendation(payload)
    return pd.Series({
        "risk_reason": reason,
        "recommended_action": action,
        "intervention_priority": "multi-factor intervention" if "; " in action else action,
    })


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    champion_file = EVAL_DIR / "champion_model.txt"
    if not champion_file.exists():
        raise FileNotFoundError("Run Phase 8 first to select the champion model.")
    champion = champion_file.read_text(encoding="utf-8").splitlines()[0].strip()
    model_path = MODEL_DIR / f"{champion}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model artifact: {model_path}. Run Phase 7 training.")

    df = pd.read_csv(FEATURES_PATH)
    model = joblib.load(model_path)
    X = df.drop(columns=["Churn"])
    probabilities = model.predict_proba(X)[:, 1]

    output = df.copy()
    if CLEANED_PATH.exists():
        ids = pd.read_csv(CLEANED_PATH, usecols=["CustomerID"])["CustomerID"]
        if len(ids) == len(output):
            output.insert(0, "CustomerID", ids)

    output["churn_probability"] = probabilities
    output["risk_tier"] = output["churn_probability"].map(risk_tier)
    output = pd.concat([output, output.apply(intervention, axis=1)], axis=1)
    output["retention_priority_score"] = (output["churn_probability"] * 100).round(2)
    output = output.sort_values(["churn_probability", "Support Calls", "Payment Delay"], ascending=False)
    output.to_csv(OUTPUT_DIR / "customer_retention_priorities.csv", index=False)

    summary = output.groupby("risk_tier", observed=True).agg(
        customers=("churn_probability", "size"),
        avg_churn_probability=("churn_probability", "mean"),
    ).reset_index()
    summary["avg_churn_probability"] = summary["avg_churn_probability"].round(4)
    summary.to_csv(OUTPUT_DIR / "risk_tier_summary.csv", index=False)

    output.groupby("recommended_action", observed=True).size().reset_index(
        name="customers"
    ).sort_values("customers", ascending=False).to_csv(
        OUTPUT_DIR / "recommended_action_summary.csv", index=False
    )

    (OUTPUT_DIR / "retention_metadata.json").write_text(json.dumps({
        "champion_model": champion,
        "risk_thresholds": RISK_THRESHOLDS,
        "rows_scored": len(output),
        "recommendation_type": "transparent rule-based intervention",
        "probability_source": "Phase 8 champion model",
    }, indent=2), encoding="utf-8")

    print(f"Champion model: {champion}")
    print(f"Customers scored: {len(output):,}")
    print(summary.to_string(index=False))

if __name__ == "__main__":
    main()
