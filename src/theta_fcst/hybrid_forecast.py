from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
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
    series,
)


@dataclass
class HybridForecaster:
    ctmc: CTMCEstimator = field(default_factory=CTMCEstimator)
    inflow_model: RidgeInflowModel = field(default_factory=RidgeInflowModel)
    active_states: set[str] = field(default_factory=lambda: ACTIVE_STATES.copy())

    def state_counts(self, events: pd.DataFrame, period: int, segment: str, existing_only: bool) -> pd.Series:
        rows = events.query("period_index == @period and segment == @segment")
        rows = cast(pd.DataFrame, rows[series(rows, "period_end").eq(True)])
        if existing_only:
            rows = rows.query("entity_start_period < @period")
        counts = {state: 0.0 for state in STATES}
        for row in cast(list[dict[str, Any]], rows.to_dict("records")):
            state = str(row["to_state"])
            counts[state] = counts.get(state, 0.0) + 1.0
        return pd.Series([counts[state] for state in STATES], index=STATES, dtype=float)

    def _period_duration(self, events: pd.DataFrame, period: int) -> float:
        period_rows = cast(pd.DataFrame, events[series(events, "period_index").eq(period)])
        duration_series = cast(pd.Series, pd.to_numeric(series(period_rows, "period_duration"), errors="coerce"))
        durations = duration_series.dropna().unique()
        if len(durations) != 1 or not np.isfinite(durations[0]) or durations[0] <= 0:
            raise ValueError(f"period {period} must have one finite positive duration")
        return float(durations[0])

    def forecast_existing(self, events: pd.DataFrame, forecast_period: int) -> pd.DataFrame:
        q = self.ctmc.estimate_generator(events.query("period_index < @forecast_period"))
        p = self.ctmc.transition_probability(q, duration=self._period_duration(events, forecast_period))
        rows: list[dict[str, object]] = []
        previous = cast(pd.DataFrame, events[series(events, "period_index").eq(forecast_period - 1)])
        for segment in sorted(series(previous, "segment").astype(str).unique()):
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

    def _validate_inputs(self, events: pd.DataFrame, features: pd.DataFrame, forecast_period: int) -> None:
        event_columns = {
            "entity_id",
            "segment",
            "entity_start_period",
            "period_index",
            "period_duration",
            "from_state",
            "to_state",
            "dwell_time",
            "transition_observed",
            "period_end",
        }
        feature_columns = {"period_index", "segment", "period_duration", "actual_inflow"}
        missing_events = sorted(event_columns - set(events.columns))
        missing_features = sorted(feature_columns - set(features.columns))
        if missing_events or missing_features:
            raise ValueError(
                f"unsupported data schema; regenerate synthetic data "
                f"(missing events={missing_events}, features={missing_features})"
            )
        if features.query("period_index < @forecast_period").empty:
            raise ValueError("forecast requires non-empty training features")

        target_features = features.query("period_index == @forecast_period")
        previous_events = events.query("period_index == @forecast_period - 1")
        target_events = events.query("period_index == @forecast_period")
        if target_features.empty or previous_events.empty or target_events.empty:
            raise ValueError("forecast period and its previous period must exist")
        if bool(series(target_features, "segment").duplicated().any()):
            raise ValueError("forecast features must contain one row per segment")

        end_rows = cast(pd.DataFrame, events[series(events, "period_end").eq(True)])
        end_counts = end_rows.groupby(["entity_id", "period_index"]).size()
        if end_counts.empty or not bool(end_counts.eq(1).all()):
            raise ValueError("each entity-period must have exactly one period_end row")

        feature_segments = set(series(target_features, "segment").astype(str))
        previous_segments = set(series(previous_events, "segment").astype(str))
        target_segments = set(series(target_events, "segment").astype(str))
        if feature_segments != previous_segments or feature_segments != target_segments:
            raise ValueError("event and feature segments must match for forecast periods")

        feature_duration_series = cast(
            pd.Series,
            pd.to_numeric(series(target_features, "period_duration"), errors="coerce"),
        )
        feature_duration = feature_duration_series.dropna().unique()
        if (
            len(feature_duration) != 1
            or not np.isfinite(feature_duration[0])
            or feature_duration[0] <= 0
            or not np.isclose(feature_duration[0], self._period_duration(events, forecast_period))
        ):
            raise ValueError("event and feature period durations must match")

    def run(self, events: pd.DataFrame, features: pd.DataFrame, forecast_period: int) -> pd.DataFrame:
        self._validate_inputs(events, features, forecast_period)
        existing = self.forecast_existing(events, forecast_period)
        train_features = features.query("period_index < @forecast_period")
        target_features = features.query("period_index == @forecast_period").copy()
        self.inflow_model.fit(train_features)
        target_features["predicted_inflow_count"] = self.inflow_model.predict(target_features)
        q = self.ctmc.estimate_generator(events.query("period_index < @forecast_period"))
        p = self.ctmc.transition_probability(q, self._period_duration(events, forecast_period))
        active_states = sorted(self.active_states)
        active_fraction = sum(cast(float, p.at["new", state]) for state in active_states)
        target_features["predicted_inflow_active_count"] = (
            series(target_features, "predicted_inflow_count") * active_fraction
        )

        active_existing = (
            existing.query("state in @active_states")
            .groupby(["forecast_period", "segment"], as_index=False)
            .agg(
                predicted_existing_active_count=("predicted_existing_count", "sum"),
                actual_existing_active_count=("actual_existing_count", "sum"),
            )
        )
        inflow = select_frame(
            target_features,
            [
                "period_index",
                "segment",
                "predicted_inflow_count",
                "predicted_inflow_active_count",
                "actual_inflow",
            ],
        ).rename(columns={"period_index": "forecast_period", "actual_inflow": "actual_inflow_count"})

        actual_rows = []
        for segment in sorted(series(target_features, "segment").astype(str).unique()):
            counts = self.state_counts(events, forecast_period, segment, existing_only=False)
            actual_rows.append(
                {
                    "forecast_period": forecast_period,
                    "segment": segment,
                    "actual_active_count": sum(cast(float, counts.at[state]) for state in active_states),
                }
            )
        actual_active = pd.DataFrame(actual_rows)
        combined = active_existing.merge(
            inflow,
            on=["forecast_period", "segment"],
            how="inner",
            validate="one_to_one",
        ).merge(
            actual_active,
            on=["forecast_period", "segment"],
            how="inner",
            validate="one_to_one",
        )
        combined["hybrid_predicted_active_count"] = (
            series(combined, "predicted_existing_active_count")
            + series(combined, "predicted_inflow_active_count")
        )
        combined["error"] = series(combined, "hybrid_predicted_active_count") - series(
            combined, "actual_active_count"
        )
        combined["absolute_error"] = series(combined, "error").abs()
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
