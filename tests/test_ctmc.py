import numpy as np
import pandas as pd

from theta_fcst.estimate_ctmc import CTMCEstimator, estimate_generator, transition_probability


def test_estimated_generator_has_ctmc_shape():
    events = pd.DataFrame(
        [
            {"from_state": "new", "to_state": "active", "dwell_time": 1.0},
            {"from_state": "new", "to_state": "paused", "dwell_time": 1.0},
            {"from_state": "active", "to_state": "completed", "dwell_time": 2.0},
            {"from_state": "paused", "to_state": "active", "dwell_time": 1.0},
        ]
    )
    q = estimate_generator(events, states=["new", "active", "paused", "completed"], absorbing_states={"completed"})
    off_diag = q.to_numpy()[~np.eye(len(q), dtype=bool)]

    assert bool(np.all(off_diag >= 0))
    assert bool(np.allclose(q.sum(axis=1).to_numpy(dtype=float), 0))
    assert q.loc["completed"].sum() == 0


def test_transition_probability_rows_sum_to_one():
    events = pd.DataFrame(
        [
            {"from_state": "new", "to_state": "active", "dwell_time": 1.0},
            {"from_state": "active", "to_state": "completed", "dwell_time": 1.0},
        ]
    )
    q = estimate_generator(events, states=["new", "active", "completed"], absorbing_states={"completed"})
    p = transition_probability(q, duration=1.0)

    assert bool(np.allclose(p.sum(axis=1).to_numpy(dtype=float), 1.0))
    assert p.loc["new", "active"] > 0


def test_ctmc_estimator_class_api_matches_function_api():
    events = pd.DataFrame(
        [
            {"from_state": "new", "to_state": "active", "dwell_time": 1.0},
            {"from_state": "active", "to_state": "active", "dwell_time": 1.0},
        ]
    )

    assert CTMCEstimator().estimate_generator(events).equals(estimate_generator(events))
