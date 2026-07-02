import numpy as np

from theta_fcst.evaluate import ForecastEvaluator, evaluate_forecast
from theta_fcst.generate_synthetic_data import SyntheticDataGenerator, generate
from theta_fcst.hybrid_forecast import HybridForecaster, run_hybrid_forecast


def test_hybrid_forecast_returns_segment_level_counts():
    events, features = generate(periods=8, seed=7)
    forecast = run_hybrid_forecast(events, features, forecast_period=6)

    assert set(forecast["segment"]) == {"alpha", "beta", "gamma"}
    assert bool(np.all(forecast["hybrid_predicted_active_count"].to_numpy(dtype=float) >= 0))
    assert bool(np.all(forecast["actual_active_count"].to_numpy(dtype=float) >= 0))
    assert {"predicted_existing_active_count", "predicted_inflow_count"}.issubset(forecast.columns)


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
