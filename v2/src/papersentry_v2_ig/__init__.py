"""Audited post-hoc Integrated Gradients for frozen V2 runs (docs/EXPLAINABILITY_AUDIT.md).

Adaptive composite Gauss–Legendre quadrature with unchanged completeness and stability gates. The path
integrand of the fine-tuned verifier carries a narrow interior transition that the original global
Gauss–Legendre ladder in ``papersentry_v2.attribution`` cannot resolve within its budget, so the path is
split into panels and the panel with the largest estimated error is bisected until every gate passes or
the gradient-evaluation budget is spent.

This package lives outside ``papersentry_v2`` on purpose: a V2 run binds the hashes of every
``papersentry_v2`` source file, so correcting the module in place would lock the frozen run out of every
command. Attribution reads frozen checkpoints and feeds no training, selection, calibration or evaluation
output; each explanation records this module's SHA-256 instead.
"""

import math
from pathlib import Path

import numpy as np
import torch


def _token_sum(tensor: torch.Tensor) -> torch.Tensor:
    """Group embedding dimensions into the per-token values that are emitted."""
    return tensor.sum(-1) if tensor.dim() > 1 else tensor


def integrate(score, baseline: torch.Tensor, actual: torch.Tensor, *, order: int = 8, panels: int = 2,
              evaluations: int = 512, atol: float = 0.001, rtol: float = 0.01,
              stability: float = 0.02) -> dict:
    """Refine path quadrature and withhold attribution unless diagnostics pass.

    Each panel [a, b] keeps a coarse order-point Gauss–Legendre estimate and the estimate from its two
    halves. The attribution is built from the halves; the coarse-minus-fine differences, summed in L1,
    bound the change between two successive resolutions. Stability requires that bound to stay within
    ``atol + stability * L1(attribution)`` both for the full embedding-dimension tensor and for the
    per-token sums that are reported. Completeness requires
    ``|f(x) - f(x') - sum(attribution)| <= atol + rtol * |f(x) - f(x')|``.
    """
    if order < 1 or panels < 1 or evaluations < 3 * order * panels or min(atol, rtol, stability) < 0:
        raise ValueError("Invalid quadrature configuration.")
    delta = actual.detach() - baseline.detach()
    baseline = baseline.detach()
    with torch.no_grad():
        endpoint_difference = float((score(actual) - score(baseline)).item())
    if not math.isfinite(endpoint_difference):
        return {"converged": False, "status": "nonfinite_endpoints", "diagnostics": [], "attribution": None}
    nodes, weights = np.polynomial.legendre.leggauss(order)
    used = 0

    def rule(a: float, b: float) -> torch.Tensor:
        nonlocal used
        total = torch.zeros_like(delta, dtype=torch.float64)
        with torch.enable_grad():
            for node, weight in zip(nodes, weights, strict=True):
                alpha = a + (float(node) + 1.0) * 0.5 * (b - a)
                point = (baseline + alpha * delta).requires_grad_(True)
                derivative, = torch.autograd.grad(score(point), point)
                total += derivative.double() * (float(weight) * 0.5 * (b - a))
        used += order
        return total

    def panel(a: float, b: float, coarse: torch.Tensor | None = None) -> dict:
        middle = 0.5 * (a + b)
        coarse = rule(a, b) if coarse is None else coarse
        left, right = rule(a, middle), rule(middle, b)
        gap = delta.double() * (coarse - left - right)
        return {"a": a, "b": b, "left": left, "right": right, "error": float(gap.abs().sum()),
                "token_error": float(_token_sum(gap).abs().sum())}

    edges = np.linspace(0.0, 1.0, panels + 1)
    active = [panel(float(a), float(b)) for a, b in zip(edges[:-1], edges[1:], strict=True)]
    diagnostics = []
    while True:
        attribution = delta.double() * sum(p["left"] + p["right"] for p in active)
        if not torch.isfinite(attribution).all():
            return {"converged": False, "status": "nonfinite_gradients", "diagnostics": diagnostics,
                    "endpoint_logit_difference": endpoint_difference, "attribution": None}
        residual = endpoint_difference - float(attribution.sum().item())
        complete = abs(residual) <= atol + rtol * abs(endpoint_difference)
        change = sum(p["error"] for p in active)
        token_change = sum(p["token_error"] for p in active)
        l1 = float(attribution.abs().sum().item())
        token_l1 = float(_token_sum(attribution).abs().sum().item())
        stable = change <= atol + stability * l1
        token_stable = token_change <= atol + stability * token_l1
        diagnostics.append({"evaluations": used, "panels": len(active), "completeness_residual": residual,
                            "l1_change": change, "l1": l1, "token_l1_change": token_change, "token_l1": token_l1,
                            "completeness_pass": complete, "stability_pass": stable,
                            "token_stability_pass": token_stable})
        if complete and stable and token_stable:
            return {"converged": True, "status": "verified_numerical_convergence", "diagnostics": diagnostics,
                    "endpoint_logit_difference": endpoint_difference, "attribution": attribution}
        if used + 4 * order > evaluations:
            return {"converged": False, "status": "quadrature_limit", "diagnostics": diagnostics,
                    "endpoint_logit_difference": endpoint_difference, "attribution": None}
        worst = max(range(len(active)), key=lambda i: active[i]["error"])
        split = active.pop(worst)
        middle = 0.5 * (split["a"] + split["b"])
        active += [panel(split["a"], middle, split["left"]), panel(middle, split["b"], split["right"])]


def explain(predictor, example, **quadrature) -> dict:
    model = predictor.model.eval()
    tokenizer = predictor.collator.tokenizer
    inputs, _ = predictor.collator([example])
    inputs = {k: v.to(predictor.device) for k, v in inputs.items()}
    ids = inputs.pop("input_ids")
    tokens = ids[0].tolist()
    active = [i for i, token in enumerate(tokens) if token not in tokenizer.all_special_ids]
    if not active or tokenizer.mask_token_id is None:
        raise ValueError("Input needs nonspecial tokens and a mask token.")
    base = ids.clone()
    base[:, active] = tokenizer.mask_token_id
    with torch.no_grad():
        actual = model.get_input_embeddings()(ids).float()
        baseline = model.get_input_embeddings()(base).float()
        logits = model(inputs_embeds=actual, **inputs).logits[0]
        target = int(logits.argmax().item())

    def score(embeddings):
        return model(inputs_embeds=embeddings, **inputs).logits[0, target]

    with torch.autocast(predictor.device.type, enabled=False):
        result = integrate(score, baseline, actual, **quadrature)
    attr = result.pop("attribution")
    named = tokenizer.convert_ids_to_tokens(tokens)
    # A failed numerical check emits diagnostics alone.
    output = [] if attr is None else [
        {"index": i, "token": named[i], "attribution": float(attr[0, i].sum().item())} for i in active
    ]
    return result | {"target_index": target, "mask_baseline": True, "tokens": output,
                     "quadrature": "adaptive composite Gauss-Legendre",
                     "interpretation": ("Numerically verified decomposition of one logit along one straight path from "
                                        "an all-[MASK] reference. Not evidence of model reasoning or faithfulness.")}


MODULE = Path(__file__).resolve()


def explain_run(folder, manifest: dict, claim_id: int | None, *, subfolder: str = "adaptive",
                **quadrature) -> dict:
    """Explain one internal validation claim of a V2 run already opened through ``open_run``.

    The JSON is always written so that failures stay on record, but token values are present only
    when every numerical gate passed; otherwise ``tokens`` is empty and ``converged`` is false.
    """
    from papersentry_v2.context import contained
    from papersentry_v2.inputs import evidence_span, existing_assets
    from papersentry_v2.training import restore
    from papersentry_v2.workflow import _corpus, _rows, _selection

    from papersentry.models.examples import Example
    from papersentry.utils.paths import sha256, write_json

    selected = _selection(folder, manifest)
    existing_assets(manifest)
    choices = [row for row in _rows(manifest, "scifact_validation")
               if row["evidence"] and (claim_id is None or row["id"] == claim_id)]
    if not choices:
        raise ValueError("Choose an internal validation claim with an annotated rationale.")
    row = choices[0]
    documents = _corpus(manifest)
    doc_id = min(map(int, row["evidence"]))
    indices = row["evidence"][str(doc_id)][0]["sentences"]
    model = restore(folder, manifest, "verifier", torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                    selected["temperatures"]["verifier"])
    example = Example(row["claim"], 0, str(row["id"]), pair=evidence_span(documents[doc_id], indices))
    result = explain(model, example, **quadrature) | {
        "claim_id": row["id"], "document_id": doc_id, "sentence_indices": indices,
        "split": "internal validation, oracle rationale supplied", "signature": manifest["signature"],
        "checkpoint": selected["checkpoints"]["verifier"],
        "implementation": {"module": "v2/src/papersentry_v2_ig/__init__.py", "sha256": sha256(MODULE)},
        "logit": "uncalibrated verifier logit of the predicted class; dividing by the verifier temperature gives "
                 "attributions of the calibrated logit",
    }
    if not result["converged"] and result["tokens"]:
        raise RuntimeError("Unverified attributions must not be written.")
    write_json(contained(folder, "explanations", subfolder, f"validation-{row['id']}.json"), result)
    return result
