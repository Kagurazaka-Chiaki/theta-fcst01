from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import pandas as pd

from .utils import ABSORBING_STATES, DATA_DIR, OUTPUT_DIR, STATES, ensure_parent, load_events, stochastic_matrix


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
    alpha: float = 0.02

    def estimate_generator(self, events: pd.DataFrame) -> pd.DataFrame:
        q = pd.DataFrame(0.0, index=self.states, columns=self.states)
        exposure: dict[str, float] = {}
        counts: dict[tuple[str, str], float] = {}

        for row in cast(list[dict[str, Any]], events.to_dict("records")):
            from_state = str(row["from_state"])
            to_state = str(row["to_state"])
            exposure[from_state] = exposure.get(from_state, 0.0) + float(row["dwell_time"])
            if from_state != to_state:
                key = (from_state, to_state)
                counts[key] = counts.get(key, 0.0) + 1.0

        for from_state in self.states:
            if from_state in self.absorbing_states:
                continue
            denom = exposure.get(from_state, 0.0) + self.alpha * (len(self.states) - 1)
            if denom <= 0:
                continue
            for to_state in self.states:
                if to_state == from_state:
                    continue
                count = counts.get((from_state, to_state), 0.0)
                q.loc[from_state, to_state] = (count + self.alpha) / denom
            q.loc[from_state, from_state] = -q.loc[from_state].sum()

        return q

    def transition_probability(self, rate_matrix: pd.DataFrame, duration: float = 1.0) -> pd.DataFrame:
        return stochastic_matrix(rate_matrix, duration)


def estimate_generator(
    events: pd.DataFrame,
    states: list[str] | None = None,
    absorbing_states: set[str] | None = None,
    alpha: float = 0.02,
) -> pd.DataFrame:
    return CTMCEstimator(
        states=states or STATES.copy(),
        absorbing_states=absorbing_states or ABSORBING_STATES.copy(),
        alpha=alpha,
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
