"""Per-model artifact folder: oof.parquet + test_probs.parquet, same layout for every model,
so tune.py can blend anything that was trained on the same folds."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from model.data import CLASSES

ART_DIR = Path("data/artifacts")
PCOLS = [f"p_{c}" for c in CLASSES]


def save_test_probs(out: Path, ids, probs: np.ndarray) -> Path:
    df = pd.DataFrame(probs, columns=PCOLS)
    df.insert(0, "id", [str(i) for i in ids])
    path = Path(out) / "test_probs.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def save_holdout_probs(out: Path, ids, labels, probs: np.ndarray) -> Path:
    """Predictions on the frozen holdout (model.holdout). Scored, never tuned on."""
    df = pd.DataFrame(probs, columns=PCOLS)
    df.insert(0, "label", list(labels))
    df.insert(0, "id", [str(i) for i in ids])
    path = Path(out) / "holdout_probs.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def load_holdout(d: str | Path) -> pd.DataFrame | None:
    p = Path(d) / "holdout_probs.parquet"
    return pd.read_parquet(p) if p.exists() else None


def load_artifact(d: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = Path(d)
    return pd.read_parquet(d / "oof.parquet"), pd.read_parquet(d / "test_probs.parquet")


def folds_path(harvest_sha: str, seed: int) -> Path:
    return Path("data/folds") / f"folds_{harvest_sha[:12]}_s{seed}.csv"
