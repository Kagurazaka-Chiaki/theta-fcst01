from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import DATA_DIR, OUTPUT_DIR, ensure_parent, load_features, select_frame


FEATURE_COLUMNS = ["period_index", "segment_code", "season_sin", "season_cos", "external_signal", "planned_inflow"]


def design_matrix(frame: pd.DataFrame, feature_columns: list[str]) -> np.ndarray:
    x = frame[feature_columns].to_numpy(dtype=float)
    return np.column_stack([np.ones(len(frame)), x])


@dataclass
class RidgeInflowModel:
    feature_columns: list[str] = field(default_factory=lambda: FEATURE_COLUMNS.copy())
    penalty: float = 1.0
    coefficients: np.ndarray | None = None

    def fit(self, frame: pd.DataFrame, target: str = "actual_inflow") -> "RidgeInflowModel":
        x = design_matrix(frame, self.feature_columns)
        y = frame[target].to_numpy(dtype=float)
        penalty_matrix = np.eye(x.shape[1]) * self.penalty
        penalty_matrix[0, 0] = 0.0
        self.coefficients = np.linalg.solve(x.T @ x + penalty_matrix, x.T @ y)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if self.coefficients is None:
            raise ValueError("model must be fitted before predict")
        x = design_matrix(frame, self.feature_columns)
        return np.maximum(0.0, x @ self.coefficients)

    def train_and_predict(self, features: pd.DataFrame, forecast_period: int) -> pd.DataFrame:
        train = features.query("period_index < @forecast_period")
        target = features.query("period_index == @forecast_period").copy()
        self.fit(train)
        target["predicted_inflow"] = self.predict(target)
        return select_frame(
            target,
            ["period_index", "period_label", "segment", "actual_inflow", "predicted_inflow"],
        ).reset_index(drop=True)


def fit_ridge(
    frame: pd.DataFrame,
    target: str = "actual_inflow",
    feature_columns: list[str] | None = None,
    penalty: float = 1.0,
) -> RidgeInflowModel:
    return RidgeInflowModel(
        feature_columns=feature_columns or FEATURE_COLUMNS.copy(),
        penalty=penalty,
    ).fit(frame, target)


def train_and_predict(features: pd.DataFrame, forecast_period: int) -> pd.DataFrame:
    return RidgeInflowModel().train_and_predict(features, forecast_period)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, default=DATA_DIR / "synthetic_features.csv")
    parser.add_argument("--forecast-period", type=int, default=10)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "regression_inflow.csv")
    args = parser.parse_args()

    predictions = RidgeInflowModel().train_and_predict(load_features(args.features), args.forecast_period)
    ensure_parent(args.output)
    predictions.to_csv(args.output, index=False)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
