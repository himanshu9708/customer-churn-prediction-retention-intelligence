RISK_THRESHOLDS = {"critical": 0.80, "high": 0.60, "medium": 0.40}


def risk_tier(probability: float) -> str:
    if probability >= RISK_THRESHOLDS["critical"]:
        return "Critical"
    if probability >= RISK_THRESHOLDS["high"]:
        return "High"
    if probability >= RISK_THRESHOLDS["medium"]:
        return "Medium"
    return "Low"


def recommendation(payload: dict) -> tuple[str, str]:
    reasons, actions = [], []
    if payload["support_calls"] >= 6:
        reasons.append("high support-call volume")
        actions.append("proactive service recovery")
    if payload["payment_delay"] >= 15:
        reasons.append("high payment delay")
        actions.append("billing/payment assistance")
    if payload["contract_length"] == "Monthly":
        reasons.append("monthly contract")
        actions.append("contract-retention offer")
    if payload["usage_frequency"] <= 10:
        reasons.append("low usage frequency")
        actions.append("product-engagement campaign")
    if payload["tenure"] <= 6:
        reasons.append("short tenure")
        actions.append("onboarding intervention")
    if not actions:
        actions.append("standard retention outreach")
    return (
        "; ".join(reasons) if reasons else "no dominant rule-based risk signal",
        "; ".join(actions),
    )
