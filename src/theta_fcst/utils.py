from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from scipy.linalg import expm


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

STATES = ["new", "active", "paused", "completed", "withdrawn"]
ACTIVE_STATES = {"new", "active", "paused"}
ABSORBING_STATES = {"completed", "withdrawn"}


def stochastic_matrix(rate_matrix: pd.DataFrame, duration: float) -> pd.DataFrame:
    if not np.isfinite(duration) or duration < 0:
        raise ValueError("duration must be finite and non-negative")
    if rate_matrix.shape[0] != rate_matrix.shape[1] or list(rate_matrix.index) != list(rate_matrix.columns):
        raise ValueError("rate matrix must be square with matching index and columns")

    q = rate_matrix.to_numpy(dtype=float)
    if not np.isfinite(q).all():
        raise ValueError("rate matrix must contain only finite values")
    off_diagonal = q.copy()
    np.fill_diagonal(off_diagonal, 0.0)
    if np.any(off_diagonal < -1e-12) or np.any(np.diag(q) > 1e-12):
        raise ValueError("rate matrix has invalid CTMC signs")
    if not np.allclose(q.sum(axis=1), 0.0, atol=1e-10):
        raise ValueError("rate matrix rows must sum to zero")

    probs = expm(q * duration)
    if np.any(probs < -1e-10) or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-10):
        raise ValueError("matrix exponential is not stochastic")
    probs[np.abs(probs) < 1e-12] = 0.0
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
