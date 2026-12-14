"""One results file for every experiment: experiments/results.csv (long format, appended).

Each row = one experiment x test season x position x predictor, with the experiment's settings (JSON),
training seasons, and metrics. Read it with pandas and pivot; nothing is judged from memory.
"""
import fcntl
import json
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results.csv"


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=RESULTS.parent).stdout.strip()
    except OSError:
        return ""


def log(experiment: str, settings: dict, metrics: pd.DataFrame) -> None:
    """metrics needs columns: test_season, train_seasons, position, predictor, plus any metric columns."""
    df = metrics.copy()
    df.insert(0, "experiment", experiment)
    df.insert(0, "logged", datetime.now().isoformat(timespec="seconds"))
    df["settings"] = json.dumps(settings, sort_keys=True, default=str)
    df["commit"] = _commit()
    with open(RESULTS.with_suffix(".lock"), "w") as lock:  # parallel jobs append to the same file
        fcntl.flock(lock, fcntl.LOCK_EX)
        if RESULTS.exists():
            df = pd.concat([pd.read_csv(RESULTS, low_memory=False), df], ignore_index=True)
        df.to_csv(RESULTS, index=False, float_format="%.4f")


def load() -> pd.DataFrame:
    return pd.read_csv(RESULTS)
