from pathlib import Path

import pytest
import torch
from papersentry_v2.budget import BudgetExpired, TrainingBudget, deadline
from papersentry_v2.context import config
from papersentry_v2.training import EarlyStop, fit, lr_factor

from papersentry.models.examples import Example
from papersentry.training.checkpoint import Checkpoints


def test_tiny_improvements_restore_true_best_without_resetting_patience():
    monitor = EarlyStop(patience=5, min_delta=0.001)
    assert monitor.observe(0.6000)
    assert monitor.observe(0.6004)
    assert monitor.observe(0.6008)
    assert monitor.best == 0.6008 and monitor.stale == 2
    assert monitor.observe(0.6011)
    assert not monitor.stopped
    for _ in range(5):
        assert not monitor.observe(0.6011)
    assert monitor.stopped


def test_scheduler_warmup_cosine_and_floor():
    levels = [lr_factor(step, 2, 9, 0.1) for step in range(20)]
    assert levels[0] < levels[1] == 1
    assert all(a >= b for a, b in zip(levels[1:], levels[2:], strict=False))
    assert levels[-1] == pytest.approx(0.1)


def test_budget_ledger_is_cumulative_and_cutoff_needs_offset(tmp_path):
    location = tmp_path / "budget.json"
    with pytest.raises(ValueError, match="UTC offset"):
        deadline("2026-12-18T20:00:00")
    first = TrainingBudget(location, 5, "2090-01-01T20:00:00+02:00")
    first.previous = 90
    first.record(force=True)
    second = TrainingBudget(location, 5, "2090-01-01T20:00:00+02:00")
    assert 209 < second.remaining() <= 210
    expired = TrainingBudget(location, 1, "2090-01-01T20:00:00+02:00")
    with pytest.raises(BudgetExpired):
        expired.guard()


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(2, 5)

    def forward(self, features):
        return self.proj(features)


def _collate(rows):
    x = torch.tensor([[float(row.text), 1] for row in rows])
    y = torch.tensor([row.label for row in rows], dtype=torch.long)
    return {"features": x}, y


class Phase:
    def __init__(self, index: Path | None = None):
        self.index = index
        self.budget = self

    def remaining(self):
        return float("inf")

    def guard(self):
        if self.index and self.index.exists():
            raise BudgetExpired("fixture deadline")

    def record(self, force=False):
        pass


def test_cpu_fit_resumes_after_budget_and_matches_continuous_fit(monkeypatch, tmp_path):
    monkeypatch.setattr("papersentry_v2.training.model_for", lambda *args: (ToyModel(), _collate))
    config_ = config() | {"max_epochs": 3, "batch": 2, "accumulate": 2}
    manifest = {"signature": "test-run", "config": config_, "assets": {}}
    rows = [Example(str(i), i % 5, str(i)) for i in range(9)]
    resumed = tmp_path / "resumed"
    continuous = tmp_path / "continuous"
    device = torch.device("cpu")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        partial = fit(resumed, manifest, "pubmed", rows, rows,
                      Phase(resumed / "checkpoints" / "pubmed" / "index.json"), device)
        assert partial["status"] == "budget_limited" and len(partial["history"]) == 1
        complete = fit(resumed, manifest, "pubmed", rows, rows, Phase(), device)
        uninterrupted = fit(continuous, manifest, "pubmed", rows, rows, Phase(), device)
    finally:
        torch.set_num_threads(threads)
    assert len(complete["history"]) == len(uninterrupted["history"]) == 3
    from papersentry_v2.training import checkpoint_for

    left = checkpoint_for(resumed, manifest, "pubmed")
    right = checkpoint_for(continuous, manifest, "pubmed")
    assert isinstance(left, Checkpoints)
    lstate, rstate = left.load("last"), right.load("last")
    assert lstate["scheduler"] == rstate["scheduler"]
    for key, value in lstate["model"].items():
        torch.testing.assert_close(value, rstate["model"][key], rtol=0, atol=0)
    assert left.load("best")["early_stop"]["best"] == max(r["validation_macro_f1"] for r in complete["history"])
    assert len(list(left.directory.glob("epoch-*.pt"))) <= 2
