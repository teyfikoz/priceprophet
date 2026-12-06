"""Tests for PriceProphet v1.3.0 — Pydantic schemas + MCP tools."""
from __future__ import annotations

import pandas as pd
import numpy as np
import pytest


def _dates(n=90):
    return [str(d.date()) for d in pd.date_range("2025-01-01", periods=n)]


def _prices(n=90, weekly=False):
    if weekly:
        return [100 + 10 * np.sin(2 * np.pi * i / 7) + i * 0.1 for i in range(n)]
    return [100 + i * 0.5 + (i % 7) * 2 for i in range(n)]


class TestPydanticSchemas:
    def test_forecast_schema_from_df(self):
        from priceprophet import PriceProphet
        from priceprophet.schemas import ForecastSchema
        pp = PriceProphet()
        df = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=90), "price": _prices()})
        result_df = pp.forecast(df, periods=10)
        schema = ForecastSchema.from_df(result_df, model="linear")
        assert len(schema.points) == 10
        assert schema.model == "linear"
        assert schema.summary
        d = schema.model_dump()
        assert isinstance(d["points"], list)
        assert "predicted_value" in d["points"][0]

    def test_model_comparison_schema(self):
        from priceprophet import PriceProphet, Forecaster
        from priceprophet.schemas import ModelComparisonSchema
        pp = PriceProphet()
        df = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=120), "price": _prices(120)})
        result_df = pp.compare_models(df)
        schema = ModelComparisonSchema.from_df(result_df)
        assert schema.best_model
        assert len(schema.rows) >= 3
        d = schema.model_dump()
        assert "best_model" in d

    def test_anomaly_schema(self):
        from priceprophet import PriceProphet
        from priceprophet.schemas import AnomalySchema
        pp = PriceProphet()
        df = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=90), "price": _prices()})
        df.loc[45, "price"] = 999.0
        result_df = pp.detect_anomalies(df)
        schema = AnomalySchema.from_df(result_df)
        assert schema.anomaly_count >= 1
        assert schema.total_points == 90
        assert any(a.is_anomaly for a in schema.anomalies)

    def test_elasticity_schema(self):
        from priceprophet import PriceProphet
        from priceprophet.schemas import ElasticitySchema
        pp = PriceProphet()
        result = pp.elasticity(pd.Series([10.0, 11.0, 12.0, 13.0]), pd.Series([100, 90, 80, 72]))
        schema = ElasticitySchema.from_result(result)
        assert isinstance(schema.elasticity, float)
        assert schema.interpretation
        d = schema.model_dump()
        assert "is_elastic" in d

    def test_seasonality_schema(self):
        from priceprophet import PriceProphet
        from priceprophet.schemas import SeasonalitySchema
        pp = PriceProphet()
        n = 180
        df = pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=n),
            "price": _prices(n, weekly=True),
        })
        result = pp.seasonality(df)
        schema = SeasonalitySchema.from_result(result)
        assert isinstance(schema.has_weekly_seasonality, bool)
        assert schema.summary

    def test_shock_impact_schema(self):
        from priceprophet import PriceProphet
        from priceprophet.schemas import ShockImpactSchema
        pp = PriceProphet()
        result = pp.simulate_impact(100.0, 0.20, "competitor")
        schema = ShockImpactSchema.from_result(result, 100.0, "competitor")
        assert schema.current_price == 100.0
        assert schema.new_price < 100.0
        assert schema.shock_type == "competitor"
        assert "shock" in schema.summary.lower()


class TestMCPServerTools:
    def test_forecast_price_basic(self):
        from priceprophet.mcp_server import forecast_price
        dates = _dates(90)
        prices = _prices(90)
        result = forecast_price(dates, prices, periods=10, model="linear")
        assert "points" in result
        assert len(result["points"]) == 10
        assert result["model"] == "linear"

    def test_forecast_price_auto(self):
        from priceprophet.mcp_server import forecast_price
        result = forecast_price(_dates(120), _prices(120), periods=7, model="auto")
        assert "points" in result
        assert len(result["points"]) == 7

    def test_forecast_ensemble_tool(self):
        from priceprophet.mcp_server import forecast_ensemble
        result = forecast_ensemble(_dates(100), _prices(100), periods=15)
        assert "points" in result
        assert len(result["points"]) == 15

    def test_compare_models_tool(self):
        from priceprophet.mcp_server import compare_models
        result = compare_models(_dates(120), _prices(120))
        assert "best_model" in result
        assert len(result["rows"]) >= 3

    def test_detect_anomalies_tool(self):
        from priceprophet.mcp_server import detect_anomalies
        prices = _prices(90)
        prices[45] = 999.0
        result = detect_anomalies(_dates(90), prices)
        assert result["anomaly_count"] >= 1
        assert result["total_points"] == 90

    def test_analyze_elasticity_tool(self):
        from priceprophet.mcp_server import analyze_elasticity
        result = analyze_elasticity(
            prices=[10.0, 11.0, 12.0, 13.0],
            demands=[100.0, 90.0, 80.0, 72.0],
        )
        assert "elasticity" in result
        assert result["elasticity"] < 0

    def test_detect_seasonality_tool(self):
        from priceprophet.mcp_server import detect_seasonality
        n = 180
        prices = _prices(n, weekly=True)
        result = detect_seasonality(_dates(n), prices)
        assert "has_weekly_seasonality" in result
        assert result["has_weekly_seasonality"] is True

    def test_simulate_shock_tool(self):
        from priceprophet.mcp_server import simulate_shock
        for shock_type in ["competitor", "supply", "demand", "regulation"]:
            result = simulate_shock(100.0, 0.20, shock_type)
            assert "new_price" in result
            assert result["current_price"] == 100.0

    def test_forecast_price_error_handling(self):
        from priceprophet.mcp_server import forecast_price
        result = forecast_price(["not-a-date"], [100.0], periods=5)
        assert "error" in result or "points" in result  # graceful handling

    def test_mcp_tools_registered(self):
        from priceprophet.mcp_server import mcp
        tool_names = [t.name for t in mcp._tool_manager.list_tools()]
        for expected in ["forecast_price", "forecast_ensemble", "compare_models",
                         "detect_anomalies", "analyze_elasticity",
                         "detect_seasonality", "simulate_shock"]:
            assert expected in tool_names, f"Tool '{expected}' not registered in MCP server"
