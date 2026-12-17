"""Persist elapsed training time and enforce a timezone-aware deadline."""

import math
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from papersentry.utils.paths import read_json, write_json


class BudgetExpired(RuntimeError):
    """The current training phase has exhausted a budget."""


def deadline(text: str) -> datetime:
    when = datetime.fromisoformat(text)
    if when.tzinfo is None:
        raise ValueError("The cutoff must include a UTC offset, for example +02:00 for Cairo in December.")
    return when.astimezone(UTC)


def usable_minutes(minutes: float, stop_at: str) -> float:
    if not math.isfinite(minutes) or minutes <= 0:
        raise ValueError("Budget minutes must be finite and positive.")
    available = min(minutes, (deadline(stop_at) - datetime.now(UTC)).total_seconds() / 60)
    if available <= 0:
        raise BudgetExpired("The requested cutoff has already passed.")
    return available


class TrainingBudget:
    def __init__(self, ledger: Path, minutes: float, stop_at: str):
        usable_minutes(minutes, stop_at)
        self.ledger = ledger
        self.limit = minutes * 60
        self.cutoff = deadline(stop_at)
        self.previous = float(read_json(ledger)["charged_seconds"]) if ledger.exists() else 0.0
        self.start = time.monotonic()
        self.last_record = self.start

    @property
    def spent(self) -> float:
        return self.previous + time.monotonic() - self.start

    def remaining(self) -> float:
        return min(self.limit - self.spent, (self.cutoff - datetime.now(UTC)).total_seconds())

    def guard(self) -> None:
        if self.remaining() <= 0:
            raise BudgetExpired("Training budget or cutoff reached.")

    def record(self, force: bool = False) -> None:
        if force or time.monotonic() - self.last_record >= 15:
            write_json(self.ledger, {"charged_seconds": self.spent, "cutoff_utc": self.cutoff.isoformat(),
                                    "limit_seconds": self.limit})
            self.last_record = time.monotonic()

    def phase(self, seconds: float | None = None):
        return Phase(self, time.monotonic() + seconds if seconds is not None else float("inf"))


@dataclass
class Phase:
    budget: TrainingBudget
    end: float

    def remaining(self) -> float:
        return min(self.budget.remaining(), self.end - time.monotonic())

    def guard(self) -> None:
        self.budget.record()
        if self.remaining() <= 0:
            raise BudgetExpired("Training phase budget or cutoff reached.")
