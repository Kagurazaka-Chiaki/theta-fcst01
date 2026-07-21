from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .hybrid_forecast import HybridForecaster
from .utils import DATA_DIR, OUTPUT_DIR, ensure_parent, load_events, load_features, series


@dataclass
class ForecastEvaluator:
    def metrics(self, actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
        actual_arr = actual.to_numpy(dtype=float)
        pred_arr = predicted.to_numpy(dtype=float)
        if len(actual_arr) == 0:
            raise ValueError("metrics require at least one row")
        if len(actual_arr) != len(pred_arr):
            raise ValueError("actual and predicted must have the same length")
        if not np.isfinite(actual_arr).all() or not np.isfinite(pred_arr).all():
            raise ValueError("actual and predicted must contain only finite values")
        err = pred_arr - actual_arr
        denom = np.sum(np.abs(actual_arr))
        return {
            "rows": float(len(actual_arr)),
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err**2))),
            "wape": float(np.sum(np.abs(err)) / denom) if denom else np.nan,
        }

    def evaluate(self, forecast: pd.DataFrame) -> pd.DataFrame:
        rows = [
            {
                "scope": "overall",
                "group": "all",
                **self.metrics(series(forecast, "actual_active_count"), series(forecast, "hybrid_predicted_active_count")),
            }
        ]
        for segment, group in forecast.groupby("segment", dropna=False):
            rows.append(
                {
                    "scope": "by_segment",
                    "group": str(segment),
                    **self.metrics(series(group, "actual_active_count"), series(group, "hybrid_predicted_active_count")),
                }
            )
        return pd.DataFrame(rows)


def metrics(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    return ForecastEvaluator().metrics(actual, predicted)


def evaluate_forecast(forecast: pd.DataFrame) -> pd.DataFrame:
    return ForecastEvaluator().evaluate(forecast)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", type=Path, default=DATA_DIR / "synthetic_events.csv")
    parser.add_argument("--features", type=Path, default=DATA_DIR / "synthetic_features.csv")
    parser.add_argument("--forecast-period", type=int, default=10)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "metrics.csv")
    args = parser.parse_args()

    forecast = HybridForecaster().run(load_events(args.events), load_features(args.features), args.forecast_period)
    report = ForecastEvaluator().evaluate(forecast)
    ensure_parent(args.output)
    report.to_csv(args.output, index=False)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
