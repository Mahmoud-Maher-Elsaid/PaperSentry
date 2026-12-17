"""Regression tests for defects found in the independent V2 audit."""

import torch
from papersentry_v2.attribution import integrate
from papersentry_v2.context import STANDARD_PRESENTATION, source_fingerprints
from papersentry_v2.workflow import DISJOINT_DEFINITION, document_disjoint

from papersentry.utils.paths import json_lines, local, read_json


def _claim(idx, docs, evidence=None):
    return {"id": idx, "claim": f"claim {idx}", "cited_doc_ids": docs, "evidence": evidence or {}}


def test_disjoint_subset_treats_validation_documents_as_seen():
    final = [_claim(1, [10]), _claim(2, [20]), _claim(3, [30], {"31": [{"label": "SUPPORT", "sentences": [0]}]})]
    train, validation = [_claim(4, [10])], [_claim(5, [31])]
    assert document_disjoint(final, train) == [1, 2]
    assert document_disjoint(final, train + validation) == [1]


def test_disjoint_subset_matches_standard_definition_on_frozen_data():
    standard = read_json(local("artifacts", "metrics", "standard", "results.json"))
    reference = standard["scifact"]["verification_document_disjoint"]
    folder = local("data", "processed", "standard")
    rows = [json_lines(folder / f"scifact_{name}.jsonl") for name in ("final", "train", "validation")]
    subset = document_disjoint(rows[0], rows[1] + rows[2])
    assert DISJOINT_DEFINITION == reference["definition"]
    assert len(subset) == reference["n_claims"]


def test_presentation_modules_do_not_bind_v2_runs():
    hashed = source_fingerprints()
    assert not any(path.rsplit("/", 1)[-1] in STANDARD_PRESENTATION and path.startswith("src/papersentry/")
                   for path in hashed)
    assert "src/papersentry/evaluation/metrics.py" in hashed
    assert "v2/src/papersentry_v2/workflow.py" in hashed


def test_ig_handles_nonzero_baseline_on_the_path():
    baseline = torch.tensor([1.0, -2.0, 0.5], dtype=torch.double)
    actual = torch.tensor([2.5, 1.0, -1.5], dtype=torch.double)

    def separable(x):
        return (x**3).sum() + 2 * x[0]

    result = integrate(separable, baseline, actual, start=2, maximum=16)
    assert result["converged"]
    expected = actual**3 - baseline**3 + torch.tensor([2 * (actual[0] - baseline[0]), 0, 0], dtype=torch.double)
    torch.testing.assert_close(result["attribution"], expected)
