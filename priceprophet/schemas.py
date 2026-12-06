"""Pydantic v2 response schemas for PriceProphet — MCP + FastAPI integration."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel


class ForecastPointSchema(BaseModel):
    date: str
    predicted_value: float
    lower_bound: float
    upper_bound: float
    model: str


class ForecastSchema(BaseModel):
    origin_code: str
    model: str
    periods: int
    points: list[ForecastPointSchema]
    summary: str

    @classmethod
    def from_df(cls, df, model: str, origin_code: str = "unknown") -> "ForecastSchema":
        points = [
            ForecastPointSchema(
                date=str(row.get("Date", row.get("date", ""))),
                predicted_value=float(row.get("Predicted_Value", 0.0)),
                lower_bound=float(row.get("Lower_Bound", 0.0)),
                upper_bound=float(row.get("Upper_Bound", 0.0)),
                model=str(row.get("model", model)),
            )
            for row in df.to_dict("records")
        ]
        last = points[-1].predicted_value if points else 0.0
        first = points[0].predicted_value if points else 0.0
        pct = ((last - first) / first * 100) if first else 0.0
        direction = "up" if pct > 0 else "down" if pct < 0 else "flat"
        return cls(
            origin_code=origin_code,
            model=model,
            periods=len(points),
            points=points,
            summary=f"{model} forecast over {len(points)} periods: trend is {direction} {abs(pct):.1f}%",
        )


class ModelComparisonRowSchema(BaseModel):
    model: str
    mae: Optional[float]
    rmse: Optional[float]
    r2: Optional[float]


class ModelComparisonSchema(BaseModel):
    best_model: str
    rows: list[ModelComparisonRowSchema]

    @classmethod
    def from_df(cls, df) -> "ModelComparisonSchema":
        rows = [
            ModelComparisonRowSchema(
                model=str(r.get("model", "")),
                mae=float(r["MAE"]) if r.get("MAE") is not None and r.get("MAE") == r.get("MAE") else None,
                rmse=float(r["RMSE"]) if r.get("RMSE") is not None and r.get("RMSE") == r.get("RMSE") else None,
                r2=float(r["R2"]) if r.get("R2") is not None and r.get("R2") == r.get("R2") else None,
            )
            for r in df.to_dict("records")
        ]
        valid = [r for r in rows if r.mae is not None]
        best = min(valid, key=lambda r: r.mae).model if valid else (rows[0].model if rows else "unknown")
        return cls(best_model=best, rows=rows)


class AnomalyPointSchema(BaseModel):
    date: str
    value: float
    z_score: float
    is_anomaly: bool


class AnomalySchema(BaseModel):
    total_points: int
    anomaly_count: int
    anomalies: list[AnomalyPointSchema]
    summary: str

    @classmethod
    def from_df(cls, df, date_col: str = "date", value_col: str = "price") -> "AnomalySchema":
        all_points = [
            AnomalyPointSchema(
                date=str(r.get(date_col, r.get("date", ""))),
                value=float(r.get(value_col, r.get("price", 0.0))),
                z_score=float(r.get("z_score", 0.0)),
                is_anomaly=bool(r.get("is_anomaly", False)),
            )
            for r in df.to_dict("records")
        ]
        anomalies = [p for p in all_points if p.is_anomaly]
        return cls(
            total_points=len(all_points),
            anomaly_count=len(anomalies),
            anomalies=anomalies,
            summary=f"Detected {len(anomalies)} anomalies in {len(all_points)} data points",
        )


class ElasticitySchema(BaseModel):
    elasticity: float
    interpretation: str
    revenue_impact: str
    is_elastic: bool
    is_inelastic: bool

    @classmethod
    def from_result(cls, result) -> "ElasticitySchema":
        e = result.elasticity
        return cls(
            elasticity=e,
            interpretation=result.interpretation,
            revenue_impact=result.revenue_impact,
            is_elastic=e < -1,
            is_inelastic=-1 <= e < 0,
        )


class SeasonalitySchema(BaseModel):
    has_weekly_seasonality: bool
    has_monthly_seasonality: bool
    dominant_period: Optional[float]
    peak_day: Optional[str]
    peak_month: Optional[str]
    autocorr_7d: Optional[float]
    autocorr_30d: Optional[float]
    summary: str

    @classmethod
    def from_result(cls, result) -> "SeasonalitySchema":
        parts = []
        if result.has_weekly_seasonality:
            parts.append("weekly")
        if result.has_monthly_seasonality:
            parts.append("monthly")
        summary = f"Seasonality detected: {', '.join(parts)}" if parts else "No significant seasonality detected"
        return cls(
            has_weekly_seasonality=result.has_weekly_seasonality,
            has_monthly_seasonality=result.has_monthly_seasonality,
            dominant_period=getattr(result, "dominant_period", None),
            peak_day=getattr(result, "peak_day", None),
            peak_month=getattr(result, "peak_month", None),
            autocorr_7d=getattr(result, "autocorr_7d", None),
            autocorr_30d=getattr(result, "autocorr_30d", None),
            summary=summary,
        )


class ShockImpactSchema(BaseModel):
    shock_type: str
    current_price: float
    new_price: float
    price_change_pct: float
    estimated_recovery_days: int
    summary: str

    @classmethod
    def from_result(cls, result: dict, current_price: float, shock_type: str) -> "ShockImpactSchema":
        new_price = float(result.get("new_price", current_price))
        pct = (new_price - current_price) / current_price * 100 if current_price else 0.0
        return cls(
            shock_type=shock_type,
            current_price=current_price,
            new_price=new_price,
            price_change_pct=pct,
            estimated_recovery_days=int(result.get("estimated_recovery_days", 0)),
            summary=f"{shock_type} shock: price {'+' if pct >= 0 else ''}{pct:.1f}% to {new_price:.2f}",
        )


__all__ = [
    "ForecastPointSchema",
    "ForecastSchema",
    "ModelComparisonSchema",
    "ModelComparisonRowSchema",
    "AnomalyPointSchema",
    "AnomalySchema",
    "ElasticitySchema",
    "SeasonalitySchema",
    "ShockImpactSchema",
]
