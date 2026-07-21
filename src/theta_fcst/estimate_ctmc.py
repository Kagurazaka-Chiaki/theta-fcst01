from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import pandas as pd

from .utils import (
    ABSORBING_STATES,
    DATA_DIR,
    OUTPUT_DIR,
    STATES,
    ensure_parent,
    load_events,
    series,
    stochastic_matrix,
)


@dataclass
class CTMCEstimator:
    """Estimate continuous-time transition rates from observed state intervals.

    CTMC is useful for this demo because transition rates are separated from the
    length of a reporting period. That makes the same model shape work when a
    calendar changes from one period system to another, instead of assuming every
    discrete step has identical duration.
    """

    states: list[str] = field(default_factory=lambda: STATES.copy())
    absorbing_states: set[str] = field(default_factory=lambda: ABSORBING_STATES.copy())

    def estimate_generator(self, events: pd.DataFrame) -> pd.DataFrame:
        required = {"from_state", "to_state", "dwell_time", "transition_observed"}
        missing = sorted(required - set(events.columns))
        if missing:
            raise ValueError(f"events missing required columns: {missing}")
        if events.empty:
            raise ValueError("events must not be empty")

        from_states = series(events, "from_state").astype(str)
        to_states = series(events, "to_state").astype(str)
        unknown = sorted((set(from_states) | set(to_states)) - set(self.states))
        if unknown:
            raise ValueError(f"events contain unknown states: {unknown}")

        dwell = cast(pd.Series, pd.to_numeric(series(events, "dwell_time"), errors="coerce"))
        if dwell.isna().any() or (dwell <= 0).any():
            raise ValueError("dwell_time must be finite and positive")
        observed = cast(pd.Series, pd.to_numeric(series(events, "transition_observed"), errors="coerce"))
        if observed.isna().any() or not observed.isin([0, 1]).all():
            raise ValueError("transition_observed must contain only 0 or 1")
        if not (observed.astype(bool).to_numpy() == from_states.ne(to_states).to_numpy()).all():
            raise ValueError("transition_observed is inconsistent with from_state/to_state")

        q = pd.DataFrame(0.0, index=self.states, columns=self.states)
        exposure: dict[str, float] = {}
        transitions: dict[tuple[str, str], int] = {}
        for row in cast(list[dict[str, Any]], events.to_dict("records")):
            from_state = str(row["from_state"])
            to_state = str(row["to_state"])
            exposure[from_state] = exposure.get(from_state, 0.0) + float(row["dwell_time"])
            if int(row["transition_observed"]) == 1:
                key = (from_state, to_state)
                transitions[key] = transitions.get(key, 0) + 1

        for from_state in self.states:
            if from_state in self.absorbing_states:
                continue
            denom = exposure.get(from_state, 0.0)
            if denom <= 0:
                continue
            for to_state in self.states:
                if to_state == from_state:
                    continue
                q.loc[from_state, to_state] = transitions.get((from_state, to_state), 0) / denom
            q.loc[from_state, from_state] = -q.loc[from_state].sum()

        return q

    def transition_probability(self, rate_matrix: pd.DataFrame, duration: float = 1.0) -> pd.DataFrame:
        return stochastic_matrix(rate_matrix, duration)


def estimate_generator(
    events: pd.DataFrame,
    states: list[str] | None = None,
    absorbing_states: set[str] | None = None,
) -> pd.DataFrame:
    return CTMCEstimator(
        states=states or STATES.copy(),
        absorbing_states=absorbing_states or ABSORBING_STATES.copy(),
    ).estimate_generator(events)


def transition_probability(rate_matrix: pd.DataFrame, duration: float = 1.0) -> pd.DataFrame:
    return CTMCEstimator().transition_probability(rate_matrix, duration)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", type=Path, default=DATA_DIR / "synthetic_events.csv")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "ctmc_generator.csv")
    args = parser.parse_args()

    q = CTMCEstimator().estimate_generator(load_events(args.events))
    ensure_parent(args.output)
    q.to_csv(args.output)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
