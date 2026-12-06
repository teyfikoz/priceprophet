"""FastMCP server for PriceProphet — exposes price intelligence tools to LLM agents."""
from __future__ import annotations

from typing import Optional

import pandas as pd
from mcp.server.fastmcp import FastMCP

from . import PriceProphet, __version__
from .schemas import (
    AnomalySchema,
    ElasticitySchema,
    ForecastSchema,
    ModelComparisonSchema,
    SeasonalitySchema,
    ShockImpactSchema,
)

mcp = FastMCP(
    "PriceProphet",
    instructions=(
        f"PriceProphet v{__version__} — multi-model price intelligence SDK. "
        "Tools: forecast prices, detect anomalies, compare models, "
        "measure price elasticity, detect seasonality, simulate market shocks."
    ),
)

_pp = PriceProphet()


def _make_df(dates: list[str], prices: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"date": pd.to_datetime(dates), "price": prices})


@mcp.tool()
def forecast_price(
    dates: list[str],
    prices: list[float],
    periods: int = 30,
    model: str = "auto",
) -> dict:
    """
    Forecast future prices using historical date/price series.

    Args:
        dates: ISO date strings, e.g. ["2025-01-01", "2025-01-02", ...]
        prices: Corresponding price values
        periods: Number of future periods to forecast (default 30)
        model: 'linear' | 'ridge' | 'polynomial' | 'ema' | 'auto' (default 'auto')

    Returns:
        ForecastSchema dict with predicted values and confidence bounds
    """
    try:
        df = _make_df(dates, prices)
        result_df = _pp.forecast(df, periods=periods, model=model)
        return ForecastSchema.from_df(result_df, model=model).model_dump()
    except Exception as exc:
        return {"error": str(exc)}


@mcp.tool()
def forecast_ensemble(
    dates: list[str],
    prices: list[float],
    periods: int = 30,
) -> dict:
    """
    Forecast using an inverse-MAE weighted ensemble of all base models.
    More robust than any single model — automatically weights better performers higher.

    Args:
        dates: ISO date strings
        prices: Corresponding price values
        periods: Number of future periods to forecast

    Returns:
        ForecastSchema dict with ensemble predicted values
    """
    try:
        df = _make_df(dates, prices)
        result_df = _pp.forecast_ensemble(df, periods=periods)
        return ForecastSchema.from_df(result_df, model="ensemble").model_dump()
    except Exception as exc:
        return {"error": str(exc)}


@mcp.tool()
def compare_models(
    dates: list[str],
    prices: list[float],
    cv_split: float = 0.8,
) -> dict:
    """
    Compare all forecast models (linear, ridge, polynomial, EMA) using train/test split.
    Returns models ranked by MAE (lower is better).

    Args:
        dates: ISO date strings
        prices: Corresponding price values
        cv_split: Train/validation split ratio (default 0.8)

    Returns:
        ModelComparisonSchema with ranked models and error metrics
    """
    try:
        df = _make_df(dates, prices)
        result_df = _pp.compare_models(df, cv_split=cv_split)
        return ModelComparisonSchema.from_df(result_df).model_dump()
    except Exception as exc:
        return {"error": str(exc)}


@mcp.tool()
def detect_anomalies(
    dates: list[str],
    prices: list[float],
    threshold: float = 2.0,
) -> dict:
    """
    Detect price anomalies using Z-score method.

    Args:
        dates: ISO date strings
        prices: Corresponding price values
        threshold: Z-score threshold for anomaly detection (default 2.0 = ±2 std devs)

    Returns:
        AnomalySchema with flagged data points and summary
    """
    try:
        df = _make_df(dates, prices)
        result_df = _pp.detect_anomalies(df, threshold=threshold)
        return AnomalySchema.from_df(result_df).model_dump()
    except Exception as exc:
        return {"error": str(exc)}


@mcp.tool()
def analyze_elasticity(
    prices: list[float],
    demands: list[float],
    method: str = "arc",
) -> dict:
    """
    Calculate price elasticity of demand.
    Elasticity < -1 = elastic (price sensitive), -1 to 0 = inelastic (price insensitive).

    Args:
        prices: Price series (at least 2 values)
        demands: Corresponding demand/quantity series (same length as prices)
        method: 'arc' (average of endpoints) or 'point' (regression-based)

    Returns:
        ElasticitySchema with elasticity coefficient and interpretation
    """
    try:
        result = _pp.elasticity(pd.Series(prices), pd.Series(demands), method=method)
        return ElasticitySchema.from_result(result).model_dump()
    except Exception as exc:
        return {"error": str(exc)}


@mcp.tool()
def detect_seasonality(
    dates: list[str],
    prices: list[float],
) -> dict:
    """
    Detect weekly, monthly, and custom seasonality patterns in price data.
    Requires at least 60 data points for reliable detection.

    Args:
        dates: ISO date strings
        prices: Corresponding price values

    Returns:
        SeasonalitySchema with detected patterns and peak periods
    """
    try:
        df = _make_df(dates, prices)
        result = _pp.seasonality(df)
        return SeasonalitySchema.from_result(result).model_dump()
    except Exception as exc:
        return {"error": str(exc)}


@mcp.tool()
def simulate_shock(
    current_price: float,
    shock_magnitude: float,
    shock_type: str = "competitor",
) -> dict:
    """
    Simulate the impact of a market shock on price and expected recovery.

    Args:
        current_price: Current market price
        shock_magnitude: Shock size as a fraction (e.g. 0.2 = 20% shock)
        shock_type: 'competitor' | 'supply' | 'demand' | 'regulation'

    Returns:
        ShockImpactSchema with new price and recovery estimate
    """
    try:
        result = _pp.simulate_impact(current_price, shock_magnitude, shock_type)
        return ShockImpactSchema.from_result(result, current_price, shock_type).model_dump()
    except Exception as exc:
        return {"error": str(exc)}


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
