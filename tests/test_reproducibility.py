import ast

import nbformat
import pytest
import torch

from papersentry.models.examples import Example
from papersentry.training.checkpoint import Checkpoints
from papersentry.training.engine import fit
from papersentry.utils.paths import local
from papersentry.utils.runtime import seed_all


class TwoFeatureModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(2, 2)

    def forward(self, features):
        return self.fc(features)


def _collate(rows):
    return {"features": torch.tensor([[float(int(row.text)), 1] for row in rows])}, torch.tensor(
        [row.label for row in rows],
    )


def test_epoch_resume_matches_uninterrupted_cpu_training(tmp_path):
    examples = [Example(str(i), i % 2, str(i)) for i in range(5)]
    config = {"seed": 615, "batch": 2, "accumulate": 2, "epochs": 2, "patience": 2}
    device = torch.device("cpu")
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        seed_all(config["seed"])
        full = Checkpoints(tmp_path / "full", "input-signature")
        fit(TwoFeatureModel(), _collate, examples, examples, config, full, device, 2, 0.01)

        class InterruptAfterCommit(Checkpoints):
            def save(self, state, best):
                super().save(state, best)
                raise KeyboardInterrupt

        seed_all(config["seed"])
        resumable = InterruptAfterCommit(tmp_path / "resume", "input-signature")
        with pytest.raises(KeyboardInterrupt):
            fit(TwoFeatureModel(), _collate, examples, examples, config, resumable, device, 2, 0.01)
        resumed = Checkpoints(tmp_path / "resume", "input-signature")
        fit(TwoFeatureModel(), _collate, examples, examples, config, resumed, device, 2, 0.01)
        continuous, restarted = full.load("last"), resumed.load("last")
        assert continuous["epoch"] == restarted["epoch"] == 1
        assert continuous["scheduler"] == restarted["scheduler"]
        for key, value in continuous["model"].items():
            torch.testing.assert_close(value, restarted["model"][key], rtol=0, atol=0)
        target = resumed.directory / resumed.metadata()["last"]["file"]
        with target.open("ab") as handle:
            handle.write(b"corrupted")
        with pytest.raises(ValueError, match="SHA-256"):
            resumed.load("last")
    finally:
        torch.set_num_threads(original_threads)


def test_notebook_has_all_sections_and_executes_without_retraining(monkeypatch):
    notebook = nbformat.read(local("notebooks", "PaperSentry_Research.ipynb"), as_version=4)
    nbformat.validate(notebook)
    assert sum("\n## " in cell.source for cell in notebook.cells if cell.cell_type == "markdown") == 30
    assert notebook.metadata.kernelspec.name == "papersentry-local"
    import IPython.display

    import papersentry.experiment as experiment

    def unexpected(*args, **kwargs):
        raise AssertionError("The notebook must not start training")

    monkeypatch.setattr(experiment, "train", unexpected)
    monkeypatch.setattr(experiment, "demo_runtime", unexpected)
    monkeypatch.setattr(IPython.display, "display", lambda *args, **kwargs: None)
    namespace = {"__name__": "__notebook__"}
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        ast.parse(cell.source)
        exec(compile(cell.source, "<research notebook>", "exec"), namespace)
