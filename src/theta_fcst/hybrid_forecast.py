from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import pandas as pd

from .estimate_ctmc import CTMCEstimator
from .regression_model import RidgeInflowModel
from .utils import (
    ACTIVE_STATES,
    DATA_DIR,
    OUTPUT_DIR,
    STATES,
    ensure_parent,
    load_events,
    load_features,
    select_frame,
)


@dataclass
class HybridForecaster:
    ctmc: CTMCEstimator = field(default_factory=CTMCEstimator)
    inflow_model: RidgeInflowModel = field(default_factory=RidgeInflowModel)
    active_states: set[str] = field(default_factory=lambda: ACTIVE_STATES.copy())

    def state_counts(self, events: pd.DataFrame, period: int, segment: str, existing_only: bool) -> pd.Series:
        rows = events.query("period_index == @period and segment == @segment")
        if existing_only:
            rows = rows.query("entity_start_period < @period")
        counts = {state: 0.0 for state in STATES}
        for row in cast(list[dict[str, Any]], rows.to_dict("records")):
            state = str(row["to_state"])
            counts[state] = counts.get(state, 0.0) + 1.0
        return pd.Series([counts[state] for state in STATES], index=STATES, dtype=float)

    def forecast_existing(self, events: pd.DataFrame, forecast_period: int) -> pd.DataFrame:
        q = self.ctmc.estimate_generator(events.query("period_index < @forecast_period"))
        p = self.ctmc.transition_probability(q, duration=1.0)
        rows: list[dict[str, object]] = []
        for segment in sorted(events["segment"].unique()):
            start = self.state_counts(events, forecast_period - 1, str(segment), existing_only=False)
            predicted = start.to_numpy(dtype=float) @ p.to_numpy(dtype=float)
            actual = self.state_counts(events, forecast_period, str(segment), existing_only=True)
            for state, pred_count, actual_count in zip(STATES, predicted, actual.to_numpy(dtype=float)):
                rows.append(
                    {
                        "forecast_period": forecast_period,
                        "segment": segment,
                        "state": state,
                        "predicted_existing_count": pred_count,
                        "actual_existing_count": actual_count,
                    }
                )
        return pd.DataFrame(rows)

    def run(self, events: pd.DataFrame, features: pd.DataFrame, forecast_period: int) -> pd.DataFrame:
        existing = self.forecast_existing(events, forecast_period)
        train_features = features.query("period_index < @forecast_period")
        target_features = features.query("period_index == @forecast_period").copy()
        self.inflow_model.fit(train_features)
        target_features["predicted_inflow_count"] = self.inflow_model.predict(target_features)

        active_existing = (
            existing[existing["state"].isin(list(self.active_states))]
            .groupby(["forecast_period", "segment"], as_index=False)
            .agg(
                predicted_existing_active_count=("predicted_existing_count", "sum"),
                actual_existing_active_count=("actual_existing_count", "sum"),
            )
        )
        inflow = select_frame(
            target_features,
            ["period_index", "segment", "predicted_inflow_count", "actual_inflow"],
        ).rename(columns={"period_index": "forecast_period", "actual_inflow": "actual_inflow_count"})
        combined = active_existing.merge(inflow, on=["forecast_period", "segment"], how="inner")
        combined["hybrid_predicted_active_count"] = (
            combined["predicted_existing_active_count"] + combined["predicted_inflow_count"]
        )
        combined["actual_active_count"] = combined["actual_existing_active_count"] + combined["actual_inflow_count"]
        combined["error"] = combined["hybrid_predicted_active_count"] - combined["actual_active_count"]
        combined["absolute_error"] = combined["error"].abs()
        return combined.sort_values(["forecast_period", "segment"], kind="stable").reset_index(drop=True)


def state_counts(frame: pd.DataFrame, period: int, segment: str, existing_only: bool) -> pd.Series:
    return HybridForecaster().state_counts(frame, period, segment, existing_only)


def forecast_existing(events: pd.DataFrame, forecast_period: int) -> pd.DataFrame:
    return HybridForecaster().forecast_existing(events, forecast_period)


def run_hybrid_forecast(events: pd.DataFrame, features: pd.DataFrame, forecast_period: int) -> pd.DataFrame:
    return HybridForecaster().run(events, features, forecast_period)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", type=Path, default=DATA_DIR / "synthetic_events.csv")
    parser.add_argument("--features", type=Path, default=DATA_DIR / "synthetic_features.csv")
    parser.add_argument("--forecast-period", type=int, default=10)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "hybrid_forecast.csv")
    args = parser.parse_args()

    forecast = HybridForecaster().run(load_events(args.events), load_features(args.features), args.forecast_period)
    ensure_parent(args.output)
    forecast.to_csv(args.output, index=False)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
