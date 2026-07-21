from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from .utils import DATA_DIR, STATES, ensure_parent


SEGMENTS = ["alpha", "beta", "gamma"]
SEGMENT_CODES = {name: idx for idx, name in enumerate(SEGMENTS)}


@dataclass
class SyntheticDataGenerator:
    periods: int = 12
    seed: int = 42
    segments: list[str] = field(default_factory=lambda: SEGMENTS.copy())

    def true_generator(self) -> pd.DataFrame:
        q = pd.DataFrame(0.0, index=STATES, columns=STATES)
        q.loc["new", ["active", "paused", "withdrawn"]] = [1.40, 0.25, 0.08]
        q.loc["active", ["paused", "completed", "withdrawn"]] = [0.30, 0.38, 0.10]
        q.loc["paused", ["active", "withdrawn"]] = [0.55, 0.18]
        for state in STATES:
            q.loc[state, state] = -q.loc[state].sum()
        return q

    def feature_rows(self, rng: np.random.Generator) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for period in range(self.periods):
            season = 2 * np.pi * period / 4
            period_duration = 1 / 3 if period < max(1, self.periods // 2) else 1 / 2
            for segment in self.segments:
                code = SEGMENT_CODES[segment]
                signal = 0.45 + 0.18 * np.sin(season + code / 3) + rng.normal(0, 0.025)
                planned = 22 + 5 * code + 3 * np.cos(season)
                actual = max(4, round(planned + 18 * signal + rng.normal(0, 2.0)))
                rows.append(
                    {
                        "period_index": period,
                        "period_label": f"p{period:02d}",
                        "period_duration": period_duration,
                        "segment": segment,
                        "segment_code": code,
                        "season_sin": np.sin(season),
                        "season_cos": np.cos(season),
                        "external_signal": signal,
                        "planned_inflow": planned,
                        "actual_inflow": int(actual),
                    }
                )
        return pd.DataFrame(rows)

    def event_rows(self, features: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        q = self.true_generator()
        live_entities: list[dict[str, object]] = []
        rows: list[dict[str, object]] = []
        next_id = 1

        records = cast(list[dict[str, Any]], features.sort_values(["period_index", "segment"]).to_dict("records"))
        for feature in records:
            for _ in range(int(feature["actual_inflow"])):
                live_entities.append(
                    {
                        "entity_id": f"e{next_id:05d}",
                        "segment": feature["segment"],
                        "state": "new",
                        "entity_start_period": int(feature["period_index"]),
                    }
                )
                next_id += 1

            for entity in live_entities:
                if entity["segment"] != feature["segment"]:
                    continue
                state = str(entity["state"])
                remaining = float(feature["period_duration"])
                spell_index = 0
                while remaining > 0:
                    rate = -cast(float, q.at[state, state])
                    wait = float(rng.exponential(1 / rate)) if rate > 0 else np.inf
                    if wait >= remaining:
                        rows.append(
                            {
                                "entity_id": entity["entity_id"],
                                "segment": entity["segment"],
                                "entity_start_period": entity["entity_start_period"],
                                "period_index": int(feature["period_index"]),
                                "period_label": feature["period_label"],
                                "period_duration": feature["period_duration"],
                                "spell_index": spell_index,
                                "from_state": state,
                                "to_state": state,
                                "dwell_time": remaining,
                                "transition_observed": 0,
                                "period_end": True,
                            }
                        )
                        break

                    probabilities = q.loc[state].clip(lower=0.0)
                    probabilities.loc[state] = 0.0
                    probabilities = probabilities / rate
                    to_state = str(rng.choice(STATES, p=probabilities.to_numpy(dtype=float)))
                    rows.append(
                        {
                            "entity_id": entity["entity_id"],
                            "segment": entity["segment"],
                            "entity_start_period": entity["entity_start_period"],
                            "period_index": int(feature["period_index"]),
                            "period_label": feature["period_label"],
                            "period_duration": feature["period_duration"],
                            "spell_index": spell_index,
                            "from_state": state,
                            "to_state": to_state,
                            "dwell_time": wait,
                            "transition_observed": 1,
                            "period_end": False,
                        }
                    )
                    remaining -= wait
                    state = to_state
                    spell_index += 1
                entity["state"] = state

        return pd.DataFrame(rows)

    def generate(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        rng = np.random.default_rng(self.seed)
        features = self.feature_rows(rng)
        events = self.event_rows(features, rng)
        return events, features


def true_generator() -> pd.DataFrame:
    return SyntheticDataGenerator().true_generator()


def generate(periods: int = 12, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    return SyntheticDataGenerator(periods=periods, seed=seed).generate()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--periods", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()

    events, features = SyntheticDataGenerator(periods=args.periods, seed=args.seed).generate()
    events_path = args.data_dir / "synthetic_events.csv"
    features_path = args.data_dir / "synthetic_features.csv"
    ensure_parent(events_path)
    with events_path.open("w", encoding="utf-8", newline="") as stream:
        events.to_csv(stream, index=False, lineterminator="\n")
    with features_path.open("w", encoding="utf-8", newline="") as stream:
        features.to_csv(stream, index=False, lineterminator="\n")
    print(f"wrote {events_path} ({len(events)} rows)")
    print(f"wrote {features_path} ({len(features)} rows)")


if __name__ == "__main__":
    main()
