"""Regression tests for the Integrated Gradients audit (docs/EXPLAINABILITY_AUDIT.md)."""

import importlib.util
import json
import shutil

import numpy as np
import pytest
import torch
from papersentry_v2 import attribution as frozen_attribution
from papersentry_v2.context import V2, contained, open_run, run_dir, source_fingerprints
from papersentry_v2.inputs import evidence_span
from papersentry_v2.training import restore
from papersentry_v2.workflow import _corpus, _rows
from papersentry_v2_ig import MODULE, explain, explain_run, integrate

from papersentry.models.examples import Example
from papersentry.utils.locking import exclusive
from papersentry.utils.paths import local, read_json, sha256

RUN = local("v2", "runs", "followup-01")
CLAIMS = (22, 52, 60)


def _narrow_transition():
    """Separable sigmoids whose path derivative peaks sharply near alpha = 0.6 (width ~0.01)."""
    actual = torch.tensor([[1.0, -0.8], [0.5, 1.4], [-1.2, 0.9]], dtype=torch.double)
    centre, sharpness = 0.6 * actual, 400.0 / actual.abs()

    def score(x):
        return torch.sigmoid(sharpness * (x - centre)).sum()

    exact = torch.sigmoid(sharpness * (actual - centre)) - torch.sigmoid(-sharpness * centre)
    return score, torch.zeros_like(actual), actual, exact


def test_adaptive_panels_resolve_a_narrow_interior_transition():
    score, baseline, actual, exact = _narrow_transition()
    result = integrate(score, baseline, actual)
    assert result["converged"] and result["diagnostics"][-1]["evaluations"] <= 512
    torch.testing.assert_close(result["attribution"], exact, atol=2e-3, rtol=0)
    torch.testing.assert_close(result["attribution"].sum(-1), exact.sum(-1), atol=2e-3, rtol=0)
    # One global rule with the old starting resolution misses the transition badly.
    nodes, weights = np.polynomial.legendre.leggauss(16)
    delta = actual - baseline
    grads = []
    for node in nodes:
        point = (baseline + (node + 1) * 0.5 * delta).requires_grad_(True)
        grads.append(torch.autograd.grad(score(point), point)[0])
    global16 = delta * sum(w * 0.5 * g for w, g in zip(weights, grads, strict=True))
    assert (global16 - exact).abs().max() > 0.05
    # The original global ladder (frozen with run followup-01) cannot verify it within 256 nodes.
    original = frozen_attribution.integrate(score, baseline, actual)
    assert original["status"] == "quadrature_limit" and original["attribution"] is None


def test_corrected_integrator_does_not_alter_run_binding():
    hashed = source_fingerprints()
    assert "v2/src/papersentry_v2/attribution.py" in hashed
    assert not any("papersentry_v2_ig" in path for path in hashed)
    if (RUN / "manifest.json").is_file():
        assert open_run(RUN)["sources"] == hashed


def test_converged_output_requires_every_gate_and_budget_limit_withholds():
    score, baseline, actual, _ = _narrow_transition()
    result = integrate(score, baseline, actual)
    last = result["diagnostics"][-1]
    assert last["completeness_pass"] and last["stability_pass"] and last["token_stability_pass"]
    assert last["l1_change"] <= 0.001 + 0.02 * last["l1"]
    assert last["token_l1_change"] <= 0.001 + 0.02 * last["token_l1"]
    limited = integrate(score, baseline, actual, evaluations=48)
    assert limited["status"] == "quadrature_limit" and limited["attribution"] is None
    assert all(row["evaluations"] <= 48 for row in limited["diagnostics"])
    with pytest.raises(ValueError):
        integrate(score, baseline, actual, evaluations=47)


@pytest.fixture(scope="module")
def verifier():
    if not (RUN / "selection.json").is_file():
        pytest.skip("No completed V2 run with a frozen verifier checkpoint.")
    manifest = read_json(RUN / "manifest.json")
    selection = read_json(RUN / "selection.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor = restore(RUN, manifest, "verifier", device, selection["temperatures"]["verifier"])
    documents = _corpus(manifest)
    rows = {r["id"]: r for r in _rows(manifest, "scifact_validation") if r["evidence"]}

    def example(claim):
        row = rows[claim]
        doc = min(map(int, row["evidence"]))
        return Example(row["claim"], 0, str(claim),
                       pair=evidence_span(documents[doc], row["evidence"][str(doc)][0]["sentences"]))

    return predictor, example


@pytest.mark.parametrize("claim", CLAIMS)
def test_internal_validation_attributions_converge_and_complete(verifier, claim):
    predictor, example = verifier
    result = explain(predictor, example(claim))
    assert result["converged"] and result["status"] == "verified_numerical_convergence"
    assert result["diagnostics"][-1]["evaluations"] <= 512
    endpoint = result["endpoint_logit_difference"]
    total = sum(token["attribution"] for token in result["tokens"])
    assert abs(endpoint - total) <= 0.001 + 0.01 * abs(endpoint)
    assert not any(module.training for module in predictor.model.modules())


def test_internal_validation_attribution_is_deterministic(verifier):
    predictor, example = verifier
    first, second = (explain(predictor, example(CLAIMS[1])) for _ in range(2))
    assert first["tokens"] == second["tokens"] and first["diagnostics"] == second["diagnostics"]


def test_internal_validation_budget_exhaustion_emits_no_tokens(verifier):
    predictor, example = verifier
    result = explain(predictor, example(CLAIMS[0]), evaluations=48)
    assert result["status"] == "quadrature_limit" and result["tokens"] == []


def _launcher():
    spec = importlib.util.spec_from_file_location("v2_explain_launcher", local("v2", "explain.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_launcher_opens_run_under_lock_and_reports_unverified(monkeypatch):
    if not (RUN / "manifest.json").is_file():
        pytest.skip("No prepared V2 run.")
    launcher, calls = _launcher(), []
    real_open = launcher.open_run

    def spy_open(folder):
        calls.append("open_run")
        return real_open(folder)

    def fake_explain(folder, manifest, claim_id):
        with pytest.raises(RuntimeError, match="holds"), exclusive(contained(V2, ".cache", "followup-01.lock")):
            pass
        calls.append(("explain_run", manifest["signature"], claim_id))
        return {"converged": False, "tokens": []}

    monkeypatch.setattr(launcher, "open_run", spy_open)
    monkeypatch.setattr(launcher, "explain_run", fake_explain)
    assert launcher.main(["--run-id", "followup-01", "--claim-id", "22"]) == 3
    assert calls == ["open_run", ("explain_run", read_json(RUN / "manifest.json")["signature"], 22)]


@pytest.mark.parametrize("tamper", ["config", "sources"])
def test_tampered_run_manifest_is_refused(tamper):
    if not (RUN / "manifest.json").is_file():
        pytest.skip("No prepared V2 run.")
    record = read_json(RUN / "manifest.json")
    if tamper == "config":
        record["config"]["seed"] += 1
    else:
        record["sources"]["v2/src/papersentry_v2/attribution.py"] = "0" * 64
    folder = run_dir("audit-tamper-check")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "manifest.json").write_text(json.dumps(record), encoding="utf-8")
        with pytest.raises(ValueError, match="changed"):
            open_run(folder)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def test_wrapper_writes_no_tokens_when_convergence_fails(verifier):
    folder = contained(RUN, "explanations", "audit-failure-check")
    try:
        result = explain_run(RUN, open_run(RUN), CLAIMS[0], subfolder="audit-failure-check", evaluations=48)
        written = read_json(folder / f"validation-{CLAIMS[0]}.json")
        assert result["status"] == written["status"] == "quadrature_limit"
        assert written["tokens"] == [] and not written["converged"]
        assert written["implementation"]["sha256"] == sha256(MODULE)
        assert written["signature"] == read_json(RUN / "manifest.json")["signature"]
    finally:
        shutil.rmtree(folder, ignore_errors=True)
