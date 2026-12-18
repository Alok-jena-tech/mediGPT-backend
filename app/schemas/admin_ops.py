from datetime import datetime
from uuid import UUID

from pydantic import BaseModel


class AiUsageLogOut(BaseModel):
    id: UUID
    user_id: UUID | None
    feature: str
    provider: str
    model_name: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    latency_ms: int
    status: str
    created_at: datetime


class FeatureUsageBreakdownOut(BaseModel):
    feature: str
    requests: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    avg_latency_ms: float


class ModelUsageBreakdownOut(BaseModel):
    provider: str
    model_name: str
    requests: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    avg_latency_ms: float


class DailyUsagePointOut(BaseModel):
    date: str
    requests: int
    cost_usd: float
    input_tokens: int
    output_tokens: int


class UsageAnalyticsOut(BaseModel):
    window_days: int
    total_requests: int
    error_requests: int
    total_input_tokens: int
    total_output_tokens: int
    total_ai_cost_usd: float
    avg_latency_ms: float
    active_patients: int
    monthly_plan_price_usd: float
    estimated_monthly_revenue_usd: float
    estimated_net_margin_usd: float
    cost_per_patient_usd: float
    by_feature: list[FeatureUsageBreakdownOut]
    by_model: list[ModelUsageBreakdownOut]
    daily_series: list[DailyUsagePointOut]
    recent_logs: list[AiUsageLogOut]
