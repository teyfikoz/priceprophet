"""
PriceProphet ML Model Lazy Loader
Lazy-loads ONNX forecast model from HuggingFace Hub.
Falls back to EMA-based rule prediction if unavailable.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

HF_REPO = "teyfikoz/priceprophet-forecast-model"
CACHE_DIR = Path.home() / ".cache" / "priceprophet"

LAG_DAYS = [1, 7, 14, 30]
FEATURE_COLS = (
    [f"lag_{d}" for d in LAG_DAYS]
    + ["rolling_mean_7", "rolling_std_7", "rolling_mean_30"]
    + ["day_of_week", "month", "day_of_month", "week_of_year"]
    + ["trend_slope"]
)


def _ema_fallback(prices: list[float], horizon: int) -> list[dict]:
    """EMA-based fallback when ML model unavailable."""
    alpha = 0.3
    ema = prices[0]
    for p in prices:
        ema = alpha * p + (1 - alpha) * ema

    std = (sum((p - ema) ** 2 for p in prices[-7:]) / 7) ** 0.5 if len(prices) >= 7 else ema * 0.05

    result = []
    for i in range(1, horizon + 1):
        result.append({
            "step": i,
            "predicted": round(ema, 2),
            "lower": round(ema - 1.96 * std, 2),
            "upper": round(ema + 1.96 * std, 2),
            "source": "ema_fallback",
        })
    return result


class ForecastModelLoader:
    """
    Lazy-loads the PriceProphet ONNX forecast model from HuggingFace Hub.
    Falls back to EMA prediction if unavailable.
    """

    def __init__(self):
        self._session = None
        self._feature_cols: Optional[list] = None
        self._loaded = False

    def _try_load(self) -> bool:
        if self._loaded:
            return self._session is not None
        try:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download

            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            model_path = hf_hub_download(repo_id=HF_REPO, filename="forecast_model.onnx", cache_dir=CACHE_DIR)
            feat_path = hf_hub_download(repo_id=HF_REPO, filename="feature_cols.json", cache_dir=CACHE_DIR)
            self._session = ort.InferenceSession(model_path)
            self._feature_cols = json.loads(Path(feat_path).read_text())
            self._loaded = True
            logger.info("PriceProphet forecast model loaded from HuggingFace Hub")
            return True
        except ImportError:
            logger.warning("onnxruntime or huggingface_hub not installed; using EMA fallback")
        except Exception as exc:
            logger.warning("PriceProphet ML model unavailable (%s); using EMA fallback", exc)
        self._loaded = True
        return False

    def _build_feature_vector(self, prices: list[float]) -> list[float]:
        import statistics
        n = len(prices)
        lags = {d: prices[-(d + 1)] if n > d else prices[0] for d in LAG_DAYS}
        last7 = prices[-7:] if n >= 7 else prices
        last30 = prices[-30:] if n >= 30 else prices
        mean7 = sum(last7) / len(last7)
        std7 = statistics.stdev(last7) if len(last7) > 1 else 0.0
        mean30 = sum(last30) / len(last30)

        import datetime
        today = datetime.date.today()
        vec = (
            [lags[d] for d in LAG_DAYS]
            + [mean7, std7, mean30]
            + [today.weekday(), today.month, today.day, today.isocalendar()[1]]
            + [n / 365.0]
        )
        return vec

    def predict(self, prices: list[float], horizon: int = 7) -> list[dict]:
        """
        Predict next `horizon` price steps given historical prices.
        Returns EMA fallback if ML model unavailable.
        """
        if len(prices) < 30:
            return _ema_fallback(prices, horizon)

        if not self._try_load() or self._session is None:
            return _ema_fallback(prices, horizon)

        try:
            import numpy as np

            results = []
            current_prices = list(prices)
            for step in range(1, horizon + 1):
                features = self._build_feature_vector(current_prices)
                x = np.array([features], dtype=np.float32)
                inp = {self._session.get_inputs()[0].name: x}
                out = self._session.run(None, inp)
                pred = float(out[0][0])
                std = abs(pred) * 0.05  # 5% uncertainty
                results.append({
                    "step": step,
                    "predicted": round(pred, 2),
                    "lower": round(pred - 1.96 * std, 2),
                    "upper": round(pred + 1.96 * std, 2),
                    "source": "ml_model",
                })
                current_prices.append(pred)

            return results
        except Exception as exc:
            logger.warning("ML inference failed (%s); falling back to EMA", exc)
            return _ema_fallback(prices, horizon)
