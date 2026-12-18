from collections import defaultdict
from datetime import UTC, datetime, timedelta
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.observability import AiUsageLog
from app.models.user import User
from app.routes.auth import require_permission
from app.schemas.admin_ops import (
    AiUsageLogOut,
    DailyUsagePointOut,
    FeatureUsageBreakdownOut,
    ModelUsageBreakdownOut,
    UsageAnalyticsOut,
)

router = APIRouter(prefix="/admin", tags=["Admin Revenue & AI Cost Analytics"])


@router.get("/analytics/usage", response_model=UsageAnalyticsOut)
async def get_usage_analytics(
    _: Annotated[User, Depends(require_permission("ai_config:manage"))],
    db: Annotated[AsyncSession, Depends(get_db)],
    days: int = Query(default=30, ge=1, le=365),
    plan_price_usd: float = Query(default=19.0, ge=0.0, le=1000.0),
) -> UsageAnalyticsOut:
    """Aggregate AI spend, token usage, latency, and estimated SaaS margin."""
    cutoff = datetime.now(UTC) - timedelta(days=days)

    logs = (
        await db.scalars(
            select(AiUsageLog)
            .where(AiUsageLog.created_at >= cutoff)
            .order_by(desc(AiUsageLog.created_at))
        )
    ).all()

    active_patients = int(
        (
            await db.scalar(
                select(func.count(User.id)).where(
                    User.role == "patient",
                    User.is_active.is_(True),
                )
            )
        )
        or 0
    )

    total_requests = len(logs)
    error_requests = sum(1 for row in logs if row.status != "success")
    total_input_tokens = sum(row.input_tokens for row in logs)
    total_output_tokens = sum(row.output_tokens for row in logs)
    total_ai_cost_usd = round(sum(row.estimated_cost_usd for row in logs), 6)
    avg_latency_ms = round(
        sum(row.latency_ms for row in logs) / total_requests if total_requests else 0.0,
        1,
    )

    estimated_monthly_revenue_usd = round(
        active_patients * plan_price_usd,
        2,
    )
    estimated_net_margin_usd = round(
        estimated_monthly_revenue_usd - total_ai_cost_usd,
        4,
    )
    cost_per_patient_usd = round(
        total_ai_cost_usd / active_patients if active_patients else 0.0,
        6,
    )

    feature_acc: dict[str, dict[str, float]] = defaultdict(
        lambda: {"requests": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "latency_sum": 0}
    )
    model_acc: dict[tuple[str, str], dict[str, float]] = defaultdict(
        lambda: {"requests": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "latency_sum": 0}
    )
    daily_acc: dict[str, dict[str, float]] = defaultdict(
        lambda: {"requests": 0, "cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0}
    )

    for row in logs:
        f_bucket = feature_acc[row.feature]
        f_bucket["requests"] += 1
        f_bucket["input_tokens"] += row.input_tokens
        f_bucket["output_tokens"] += row.output_tokens
        f_bucket["cost_usd"] += row.estimated_cost_usd
        f_bucket["latency_sum"] += row.latency_ms

        m_bucket = model_acc[(row.provider, row.model_name)]
        m_bucket["requests"] += 1
        m_bucket["input_tokens"] += row.input_tokens
        m_bucket["output_tokens"] += row.output_tokens
        m_bucket["cost_usd"] += row.estimated_cost_usd
        m_bucket["latency_sum"] += row.latency_ms

        created_utc = (
            row.created_at
            if row.created_at.tzinfo is not None
            else row.created_at.replace(tzinfo=UTC)
        ).astimezone(UTC)
        day_key = created_utc.strftime("%Y-%m-%d")
        d_bucket = daily_acc[day_key]
        d_bucket["requests"] += 1
        d_bucket["cost_usd"] += row.estimated_cost_usd
        d_bucket["input_tokens"] += row.input_tokens
        d_bucket["output_tokens"] += row.output_tokens

    by_feature = [
        FeatureUsageBreakdownOut(
            feature=feat,
            requests=int(vals["requests"]),
            input_tokens=int(vals["input_tokens"]),
            output_tokens=int(vals["output_tokens"]),
            cost_usd=round(float(vals["cost_usd"]), 6),
            avg_latency_ms=round(float(vals["latency_sum"]) / vals["requests"], 1),
        )
        for feat, vals in sorted(
            feature_acc.items(), key=lambda item: item[1]["cost_usd"], reverse=True
        )
    ]

    by_model = [
        ModelUsageBreakdownOut(
            provider=prov,
            model_name=mod,
            requests=int(vals["requests"]),
            input_tokens=int(vals["input_tokens"]),
            output_tokens=int(vals["output_tokens"]),
            cost_usd=round(float(vals["cost_usd"]), 6),
            avg_latency_ms=round(float(vals["latency_sum"]) / vals["requests"], 1),
        )
        for (prov, mod), vals in sorted(
            model_acc.items(), key=lambda item: item[1]["cost_usd"], reverse=True
        )
    ]

    daily_series = [
        DailyUsagePointOut(
            date=day_key,
            requests=int(vals["requests"]),
            cost_usd=round(float(vals["cost_usd"]), 6),
            input_tokens=int(vals["input_tokens"]),
            output_tokens=int(vals["output_tokens"]),
        )
        for day_key, vals in sorted(daily_acc.items())
    ]

    recent_logs = [
        AiUsageLogOut(
            id=row.id,
            user_id=row.user_id,
            feature=row.feature,
            provider=row.provider,
            model_name=row.model_name,
            input_tokens=row.input_tokens,
            output_tokens=row.output_tokens,
            estimated_cost_usd=round(row.estimated_cost_usd, 6),
            latency_ms=row.latency_ms,
            status=row.status,
            created_at=row.created_at,
        )
        for row in logs[:25]
    ]

    return UsageAnalyticsOut(
        window_days=days,
        total_requests=total_requests,
        error_requests=error_requests,
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        total_ai_cost_usd=total_ai_cost_usd,
        avg_latency_ms=avg_latency_ms,
        active_patients=active_patients,
        monthly_plan_price_usd=plan_price_usd,
        estimated_monthly_revenue_usd=estimated_monthly_revenue_usd,
        estimated_net_margin_usd=estimated_net_margin_usd,
        cost_per_patient_usd=cost_per_patient_usd,
        by_feature=by_feature,
        by_model=by_model,
        daily_series=daily_series,
        recent_logs=recent_logs,
    )
