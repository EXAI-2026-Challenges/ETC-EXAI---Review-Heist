"""Run logger: one JSON per run in runs/. This folder is the reproducibility record."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import traceback
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def git_state() -> dict[str, Any]:
    status = _git("status", "--porcelain")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(status) if status is not None else None,
    }


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Run:
    def __init__(self, name: str, params: dict[str, Any]):
        self.name = name
        self.record: dict[str, Any] = {
            "name": name,
            "status": "running",
            "start": _now(),
            "end": None,
            "git": git_state(),
            "python": platform.python_version(),
            "uv_lock_sha256": file_sha256(lock) if (lock := ROOT / "uv.lock").exists() else None,
            "params": params,
            "data": {},
            "results": {},
        }

    def add_data(self, label: str, path: str | Path) -> None:
        """Record a dataset file by sha256 so the exact version is pinned."""
        self.record["data"][label] = {"path": str(path), "sha256": file_sha256(path)}

    def log(self, **results: Any) -> None:
        self.record["results"].update(results)


@contextmanager
def start_run(name: str, runs_dir: str | Path | None = None, **params: Any):
    """Write runs/<UTC timestamp>_<name>.json on exit, even if the run fails."""
    run = Run(name, params)
    runs_dir = Path(runs_dir or os.environ.get("HEIST_RUNS_DIR") or RUNS_DIR)
    runs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = runs_dir / f"{stamp}_{name}.json"
    run.path = path
    try:
        yield run
        run.record["status"] = "ok"
    except BaseException:
        run.record["status"] = "failed"
        run.record["error"] = traceback.format_exc()
        raise
    finally:
        run.record["end"] = _now()
        path.write_text(json.dumps(run.record, indent=2, ensure_ascii=False, default=str))
