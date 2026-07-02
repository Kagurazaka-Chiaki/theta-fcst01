from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

STATES = ["new", "active", "paused", "completed", "withdrawn"]
ACTIVE_STATES = {"new", "active", "paused"}
ABSORBING_STATES = {"completed", "withdrawn"}


def matrix_exponential(matrix: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eig(matrix)
    result = vectors @ np.diag(np.exp(values)) @ np.linalg.inv(vectors)
    return np.real_if_close(result, tol=1000).real


def stochastic_matrix(rate_matrix: pd.DataFrame, duration: float) -> pd.DataFrame:
    probs = matrix_exponential(rate_matrix.to_numpy(dtype=float) * duration)
    probs = np.clip(probs, 0.0, None)
    row_sums = probs.sum(axis=1, keepdims=True)
    probs = np.divide(probs, row_sums, out=np.zeros_like(probs), where=row_sums > 0)
    return pd.DataFrame(probs, index=rate_matrix.index, columns=rate_matrix.columns)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def load_events(path: Path = DATA_DIR / "synthetic_events.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def load_features(path: Path = DATA_DIR / "synthetic_features.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def series(frame: pd.DataFrame, column: str) -> pd.Series:
    return cast(pd.Series, frame[column])


def select_frame(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return cast(pd.DataFrame, frame[columns])
