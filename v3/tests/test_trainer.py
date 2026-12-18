"""Trainer behaviour on a tiny CPU model: early stopping, resume after interruption, signature guards."""

import math

import pytest
import torch
from papersentry_v2.inputs import WeightedExample, imbalance
from papersentry_v3 import precision, trainer
from torch import nn


class TinyCollator:
    def __call__(self, rows):
        feats = torch.zeros(len(rows), 8)
        for i, r in enumerate(rows):
            for token in (r.text + " " + r.pair).split():
                feats[i, hash(token) % 8] += 1.0
        return {"features": feats}, torch.tensor([r.label for r in rows])


class Tiny(nn.Module):
    def __init__(self, classes):
        super().__init__()
        torch.manual_seed(0)
        self.drop = nn.Dropout(0.5)
        self.linear = nn.Linear(8, classes)

    def forward(self, features):
        return self.linear(self.drop(features))


def _rows(n=48, classes=3):
    words = ["alpha", "beta", "gamma", "delta", "eps", "zeta"]
    return [WeightedExample(f"{words[i % 6]} claim", i % classes, str(i), pair=f"{words[(i * 7) % 6]} text",
                            weight=1.0 if i % 4 else 0.5) for i in range(n)]


@pytest.fixture
def tiny(monkeypatch):
    monkeypatch.setattr(trainer, "model_for", lambda job, h: (Tiny(len(trainer.TASK_LABELS[job])), TinyCollator()))
    rows = _rows()
    return {"train": rows, "validation": _rows(24), "train_probe": rows[:24]}


OPTIONS = {"selection": "macro_f1", "loss": "sqrt_balanced"}


def test_monitor_keeps_true_best_but_counts_only_meaningful_improvement():
    m = trainer.Monitor("max", patience=2, min_delta=0.01)
    assert m.observe(0.50, 1)
    assert m.observe(0.505, 2) and m.stale == 1          # new best, but below min_delta
    assert not m.observe(0.40, 3) and m.stale == 2 and m.stopped
    assert m.best == 0.505 and m.best_epoch == 2
    low = trainer.Monitor("min", patience=5, min_delta=0.001)
    low.observe(0.9, 1)
    assert low.observe(0.7, 2) and low.stale == 0 and not low.observe(0.8, 3) and low.best_epoch == 2
    with pytest.raises(ValueError):
        low.observe(math.nan, 4)


def test_sqrt_weights_match_v2_and_inverse_weights_clip():
    rows = _rows(60)
    v2 = imbalance(rows, 3)["loss_weights"]
    assert trainer.class_weights(rows, 3, "sqrt_balanced")["loss_weights"] == pytest.approx(v2)
    skewed = [WeightedExample("c", 0, "1", pair="p")] * 100 + [WeightedExample("c", 1, "2", pair="p")]
    w = trainer.class_weights(skewed, 2, "inverse_balanced")["loss_weights"]
    assert w == [pytest.approx(0.505), 3.0]
    with pytest.raises(ValueError):
        trainer.class_weights(skewed[:10], 2, "sqrt_balanced")


def test_learning_rate_schedule_warms_up_then_decays_to_floor():
    f = [trainer.lr_factor(s, warmup=4, horizon=20, floor=0.1) for s in range(30)]
    assert f[0] == 0.25 and f[3] == 1.0 and f[4] == pytest.approx(1.0)
    assert all(a >= b for a, b in zip(f[4:20], f[5:21], strict=True))
    assert f[20] == pytest.approx(0.1) and f[29] == pytest.approx(0.1)


def test_recall_at_3_uses_whole_rationales_and_ignores_unlabeled():
    groups = [{"rationales": [[0, 4]], "sentences": []}, {"rationales": [[2], [5, 6]], "sentences": []}]
    ranked = [[(0, .9), (4, .8), (1, .7), (2, .1)], [(2, .9), (5, .8), (1, .7), (6, .6)]]
    out = trainer.recall_at_k(groups, ranked)
    assert out["rationale_recall_at_k"] == pytest.approx(2 / 3) and out["sentence_recall_at_k"] == pytest.approx(4 / 5)


def test_overfit_summary_flags_selection_after_nll_minimum():
    history = [{"validation_nll": v, "train_probe_nll": t, "train_minus_validation_macro_f1": 0.1,
                "validation_minus_train_nll": v - t} for v, t in [(0.8, 0.9), (0.6, 0.6), (0.7, 0.4), (0.9, 0.2)]]
    d = trainer.overfit_summary(history, 4)
    assert d["min_validation_nll_epoch"] == 2 and d["flag_selected_after_nll_minimum"]
    assert d["overfitting_onset_epoch"] == 3


def test_fit_resumes_after_interruption_identically(tiny, scratch, monkeypatch):
    device = torch.device("cpu")
    reference = trainer.fit("verifier", tiny, OPTIONS, scratch / "ref", 7, device, "fp32", max_epochs=4,
                            data_identity="d")
    original = trainer._epoch
    calls = {"n": 0}

    def interrupted(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return original(*args, **kwargs)

    monkeypatch.setattr(trainer, "_epoch", interrupted)
    with pytest.raises(KeyboardInterrupt):
        trainer.fit("verifier", tiny, OPTIONS, scratch / "run", 7, device, "fp32", max_epochs=4, data_identity="d")
    assert (scratch / "run" / "checkpoints" / "index.json").exists() and not (scratch / "run" / "report.json").exists()
    monkeypatch.setattr(trainer, "_epoch", original)
    resumed = trainer.fit("verifier", tiny, OPTIONS, scratch / "run", 7, device, "fp32", max_epochs=4,
                          data_identity="d")
    assert [h["weighted_training_loss"] for h in resumed["history"]] == pytest.approx(
        [h["weighted_training_loss"] for h in reference["history"]])
    assert resumed["selected_epoch"] == reference["selected_epoch"]
    assert not (scratch / "run" / "checkpoints").exists() and (scratch / "run" / "best_weights.pt").exists()


def test_fit_refuses_to_mix_changed_configurations(tiny, scratch, monkeypatch):
    device = torch.device("cpu")
    original = trainer._epoch
    monkeypatch.setattr(trainer, "_epoch", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt)
                        if a[9] == 1 else original(*a, **k))
    with pytest.raises(KeyboardInterrupt):
        trainer.fit("verifier", tiny, OPTIONS, scratch / "x", 7, device, "fp32", max_epochs=3, data_identity="d")
    monkeypatch.setattr(trainer, "_epoch", original)
    with pytest.raises(ValueError, match="signature"):
        trainer.fit("verifier", tiny, OPTIONS, scratch / "x", 8, device, "fp32", max_epochs=3, data_identity="d")
    done = trainer.fit("verifier", tiny, OPTIONS, scratch / "y", 7, device, "fp32", max_epochs=2, data_identity="d")
    with pytest.raises(ValueError, match="different configuration"):
        trainer.fit("verifier", tiny, OPTIONS, scratch / "y", 7, device, "fp32", max_epochs=2, data_identity="other")
    assert done["status"] == "epoch_ceiling" and done["epochs_run"] == 2


def test_early_stopping_ends_before_ceiling_and_restores_best(tiny, scratch, monkeypatch):
    scores = iter([0.5, 0.6, 0.55, 0.58, 0.59, 0.4, 0.3, 0.2, 0.1, 0.1])
    monkeypatch.setattr(trainer, "diagnose", lambda pred, rows, classes: {"nll": 0.5, "macro_f1": next(scores)}
                        if rows is tiny["validation"] else {"nll": 0.4, "macro_f1": 0.9})
    report = trainer.fit("verifier", tiny, OPTIONS, scratch / "es", 7, torch.device("cpu"), "fp32", max_epochs=100,
                         data_identity="d")
    assert report["status"] == "early_stopping" and report["selected_epoch"] == 2 and report["epochs_run"] == 7


def test_precision_trajectory_disables_dropout():
    model = Tiny(3)
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    batches = [TinyCollator()(_rows(12))]
    a = precision.loss_trajectory(model, initial, batches, False, torch.device("cpu"))
    b = precision.loss_trajectory(model, initial, batches, False, torch.device("cpu"))
    assert not model.training and a == b
