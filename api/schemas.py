from pydantic import BaseModel, ConfigDict, Field, field_validator
from src.data.validation import CATEGORIES


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    age: int = Field(ge=0, le=120)
    gender: str
    tenure: int = Field(ge=0)
    usage_frequency: int = Field(ge=0)
    support_calls: int = Field(ge=0)
    payment_delay: int = Field(ge=0)
    subscription_type: str
    contract_length: str
    total_spend: float = Field(ge=0)
    last_interaction: int = Field(ge=0)

    @field_validator("gender", "subscription_type", "contract_length")
    @classmethod
    def check_category(cls, value, info):
        field = info.field_name.replace("_", " ").title()
        value = value.strip()
        if value not in CATEGORIES[field]:
            raise ValueError("Allowed values are " + ", ".join(CATEGORIES[field]))
        return value


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customers: list[PredictionRequest] = Field(min_length=1, max_length=100)


class PredictionResponse(BaseModel):
    churn_probability: float
    risk_tier: str
    recommended_action: str
    risk_reason: str
    retention_priority_score: float
