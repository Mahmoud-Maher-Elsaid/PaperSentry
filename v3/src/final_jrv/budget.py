"""Wall-clock budget: the session clock starts at Phase 0 (BUDGET.json) and is never reset by run_final.ps1."""

import os
import time
from datetime import UTC, datetime

from final_jrv.config import RESULTS, RUNS, STATUS_FILE, STOP_FILE, load, read_json

BUDGET_FILE = RESULTS / "BUDGET.json"


def total_minutes() -> float:
    """Configured total (300); FINAL_JRV_BUDGET_MINUTES may only lower it. The start time never resets."""
    configured = load()["budget"]["total_minutes"]
    override = os.environ.get("FINAL_JRV_BUDGET_MINUTES")
    return min(configured, float(override)) if override else configured


def start() -> float:
    stamp = read_json(BUDGET_FILE)["session_start_utc"]
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()


def elapsed_minutes() -> float:
    return (time.time() - start()) / 60


def remaining_minutes() -> float:
    return total_minutes() - elapsed_minutes()


def can_afford(projected_minutes: float, keep_reserve: bool = True) -> bool:
    b = load()["budget"]
    reserve = b["reserve_minutes"] if keep_reserve else 0
    return elapsed_minutes() + projected_minutes * (1 + b["margin_fraction"]) + reserve <= total_minutes()


def hard_deadline_reached(keep_reserve: bool = True) -> bool:
    b = load()["budget"]
    reserve = b["reserve_minutes"] if keep_reserve else 0
    return elapsed_minutes() + reserve >= total_minutes()


def stop_requested() -> bool:
    return STOP_FILE.exists()


def status(**fields) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    fields = {"utc": datetime.now(UTC).strftime("%H:%M:%S"), "elapsed_min": round(elapsed_minutes(), 1),
              "remaining_min": round(remaining_minutes(), 1)} | fields
    STATUS_FILE.write_text(" | ".join(f"{k}={v}" for k, v in fields.items()) + "\n", encoding="utf-8")


def projected_job_minutes(pairs_per_epoch: int, samples_per_s: float, val_seconds: float, epochs: float) -> float:
    return epochs * (pairs_per_epoch / max(samples_per_s, 1e-6) + val_seconds) / 60
