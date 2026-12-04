"""Loghează fiecare încercare în runs/attempts.jsonl (sursa pentru tabelul de metrici)."""
import json
import time
from dataclasses import asdict
from pathlib import Path

from core.types import SolveResult

LOG_PATH = Path("runs/attempts.jsonl")


def log_attempt(captcha: str, detected: str | None, conf: float, result: SolveResult, **extra) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "captcha": captcha,
        "detected": detected,
        "conf": round(conf, 3),
        **asdict(result),
        **extra,
    }
    with LOG_PATH.open("a") as f:
        f.write(json.dumps(row, default=str) + "\n")
