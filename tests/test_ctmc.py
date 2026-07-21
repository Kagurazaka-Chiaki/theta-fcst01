import numpy as np
import pandas as pd
import pytest

from theta_fcst.estimate_ctmc import CTMCEstimator, estimate_generator, transition_probability
from theta_fcst.utils import stochastic_matrix


def test_estimated_generator_has_ctmc_shape():
    events = pd.DataFrame(
        [
            {"from_state": "new", "to_state": "active", "dwell_time": 1.0, "transition_observed": 1},
            {"from_state": "new", "to_state": "paused", "dwell_time": 1.0, "transition_observed": 1},
            {"from_state": "active", "to_state": "completed", "dwell_time": 2.0, "transition_observed": 1},
            {"from_state": "paused", "to_state": "active", "dwell_time": 1.0, "transition_observed": 1},
        ]
    )
    q = estimate_generator(events, states=["new", "active", "paused", "completed"], absorbing_states={"completed"})
    off_diag = q.to_numpy()[~np.eye(len(q), dtype=bool)]

    assert bool(np.all(off_diag >= 0))
    assert bool(np.allclose(q.sum(axis=1).to_numpy(dtype=float), 0))
    assert q.loc["completed"].sum() == 0
    assert q.loc["new", "active"] == 0.5
    assert q.loc["new", "paused"] == 0.5
    assert q.loc["active", "completed"] == 0.5
    assert q.loc["paused", "active"] == 1.0


def test_transition_probability_rows_sum_to_one():
    events = pd.DataFrame(
        [
            {"from_state": "new", "to_state": "active", "dwell_time": 1.0, "transition_observed": 1},
            {"from_state": "active", "to_state": "completed", "dwell_time": 1.0, "transition_observed": 1},
        ]
    )
    q = estimate_generator(events, states=["new", "active", "completed"], absorbing_states={"completed"})
    p = transition_probability(q, duration=1.0)

    assert bool(np.allclose(p.sum(axis=1).to_numpy(dtype=float), 1.0))
    assert p.loc["new", "active"] > 0


def test_ctmc_estimator_class_api_matches_function_api():
    events = pd.DataFrame(
        [
            {"from_state": "new", "to_state": "active", "dwell_time": 1.0, "transition_observed": 1},
            {"from_state": "active", "to_state": "active", "dwell_time": 1.0, "transition_observed": 0},
        ]
    )

    assert CTMCEstimator().estimate_generator(events).equals(estimate_generator(events))


def test_matrix_exponential_handles_defective_generator():
    q = pd.DataFrame(
        [[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0], [0.0, 0.0, 0.0]],
        index=list("abc"),
        columns=list("abc"),
    )
    decay = np.exp(-1.0)
    expected = np.array(
        [[decay, decay, 1 - 2 * decay], [0.0, decay, 1 - decay], [0.0, 0.0, 1.0]]
    )

    assert np.allclose(stochastic_matrix(q, 1.0).to_numpy(), expected, atol=1e-12)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("dwell_time", 0.0, "dwell_time"),
        ("from_state", "unknown", "unknown states"),
        ("transition_observed", 0, "inconsistent"),
    ],
)
def test_estimator_rejects_invalid_events(column, value, message):
    event = {
        "from_state": "new",
        "to_state": "active",
        "dwell_time": 1.0,
        "transition_observed": 1,
    }
    event[column] = value

    with pytest.raises(ValueError, match=message):
        estimate_generator(pd.DataFrame([event]))
