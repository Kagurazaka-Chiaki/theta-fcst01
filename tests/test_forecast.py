from typing import cast

import numpy as np
import pandas as pd
import pytest

from theta_fcst.estimate_ctmc import CTMCEstimator
from theta_fcst.evaluate import ForecastEvaluator, evaluate_forecast, metrics
from theta_fcst.generate_synthetic_data import SyntheticDataGenerator, generate
from theta_fcst.hybrid_forecast import HybridForecaster, run_hybrid_forecast
from theta_fcst.utils import ACTIVE_STATES, series


def test_hybrid_forecast_returns_segment_level_counts():
    events, features = generate(periods=8, seed=7)
    forecast = run_hybrid_forecast(events, features, forecast_period=6)

    departed_inflow = events[
        events["period_index"].eq(6)
        & events["period_end"].eq(True)
        & events["entity_start_period"].eq(6)
        & ~events["to_state"].isin(list(ACTIVE_STATES))
    ]
    assert not departed_inflow.empty

    assert set(forecast["segment"]) == {"alpha", "beta", "gamma"}
    assert bool(np.all(forecast["hybrid_predicted_active_count"].to_numpy(dtype=float) >= 0))
    assert bool(np.all(forecast["actual_active_count"].to_numpy(dtype=float) >= 0))
    assert {
        "predicted_existing_active_count",
        "predicted_inflow_count",
        "predicted_inflow_active_count",
    }.issubset(forecast.columns)

    truth = (
        events[
            events["period_index"].eq(6)
            & events["period_end"].eq(True)
            & events["to_state"].isin(list(ACTIVE_STATES))
        ]
        .groupby("segment")
        .size()
    )
    assert forecast.set_index("segment")["actual_active_count"].to_dict() == truth.astype(float).to_dict()


def test_evaluation_reports_overall_and_segment_metrics():
    events, features = generate(periods=8, seed=9)
    forecast = run_hybrid_forecast(events, features, forecast_period=6)
    report = evaluate_forecast(forecast)

    assert "overall" in set(report["scope"])
    assert set(report["group"]).issuperset({"all", "alpha", "beta", "gamma"})
    assert bool(np.all(report["mae"].to_numpy(dtype=float) >= 0))


def test_class_pipeline_matches_function_wrappers():
    events, features = SyntheticDataGenerator(periods=8, seed=11).generate()

    forecast = HybridForecaster().run(events, features, forecast_period=6)
    wrapped = run_hybrid_forecast(events, features, forecast_period=6)
    report = ForecastEvaluator().evaluate(forecast)

    assert forecast.equals(wrapped)
    assert "overall" in set(report["scope"])


def test_generated_ctmc_spells_cover_each_period_exactly():
    events, _ = generate(periods=6, seed=3)
    keys = ["entity_id", "period_index"]
    end_counts = cast(pd.Series, events[events["period_end"].eq(True)].groupby(keys).size())
    exposure = cast(pd.Series, events.groupby(keys)["dwell_time"].sum())
    durations = cast(pd.Series, events.groupby(keys)["period_duration"].first())

    assert bool(end_counts.eq(1).all())
    assert np.allclose(exposure.to_numpy(), durations.to_numpy())


def test_existing_and_inflow_use_the_forecast_period_duration():
    events, features = generate(periods=8, seed=13)
    forecaster = HybridForecaster()
    forecast = forecaster.run(events, features, forecast_period=6)
    existing = forecaster.forecast_existing(events, forecast_period=6)
    previous = cast(
        pd.Series,
        events[events["period_index"].eq(5) & events["period_end"].eq(True)].groupby("segment").size(),
    )

    predicted_total = cast(pd.Series, existing.groupby("segment")["predicted_existing_count"].sum())
    assert np.allclose(predicted_total.loc[previous.index], previous.to_numpy(dtype=float))

    training_events = cast(pd.DataFrame, events[events["period_index"] < 6])
    q = CTMCEstimator().estimate_generator(training_events)
    target_features = cast(pd.DataFrame, features[features["period_index"].eq(6)])
    duration = float(series(target_features, "period_duration").iloc[0])
    p = CTMCEstimator().transition_probability(q, duration)
    active_fraction = float(p.loc["new", sorted(ACTIVE_STATES)].sum())
    assert np.allclose(
        forecast["predicted_inflow_active_count"],
        forecast["predicted_inflow_count"] * active_fraction,
    )


def test_forecast_rejects_missing_period_and_segment_mismatch():
    events, features = generate(periods=8, seed=5)
    with pytest.raises(ValueError, match="must exist"):
        run_hybrid_forecast(events, features, forecast_period=99)

    mismatched = cast(
        pd.DataFrame,
        features[~((features["period_index"] == 6) & (features["segment"] == "gamma"))],
    )
    with pytest.raises(ValueError, match="segments must match"):
        run_hybrid_forecast(events, mismatched, forecast_period=6)

    with pytest.raises(ValueError, match="regenerate synthetic data"):
        run_hybrid_forecast(events.drop(columns=["period_end"]), features, forecast_period=6)


def test_wape_uses_total_actual_and_validates_inputs():
    report = metrics(pd.Series([0.0, 2.0]), pd.Series([1.0, 1.0]))
    assert report["wape"] == 1.0
    assert np.isnan(metrics(pd.Series([0.0]), pd.Series([1.0]))["wape"])
    with pytest.raises(ValueError, match="at least one"):
        metrics(pd.Series(dtype=float), pd.Series(dtype=float))
