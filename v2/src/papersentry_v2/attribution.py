"""Adaptive Gauss–Legendre Integrated Gradients with completeness and stability gates."""

import math

import numpy as np
import torch


def integrate(score, baseline: torch.Tensor, actual: torch.Tensor, *, start: int = 16, maximum: int = 256,
              atol: float = 0.001, rtol: float = 0.01, stability: float = 0.02) -> dict:
    """Refine path quadrature and withhold attribution unless diagnostics pass."""
    if not 2 <= start <= maximum or min(atol, rtol, stability) < 0:
        raise ValueError("Invalid quadrature configuration.")
    delta = actual.detach() - baseline.detach()
    baseline = baseline.detach()
    with torch.no_grad():
        endpoint_difference = float((score(actual) - score(baseline)).item())
    if not math.isfinite(endpoint_difference):
        return {"converged": False, "status": "nonfinite_endpoints", "diagnostics": [], "attribution": None}
    diagnostics = []
    previous = None
    steps = start
    while True:
        nodes, weights = np.polynomial.legendre.leggauss(steps)
        integrated = torch.zeros_like(delta, dtype=torch.float64)
        with torch.enable_grad():
            for node, weight in zip(nodes, weights, strict=True):
                point = (baseline + ((float(node) + 1.0) * 0.5) * delta).requires_grad_(True)
                derivative, = torch.autograd.grad(score(point), point)
                integrated += derivative.double() * (float(weight) * 0.5)
        attribution = delta.double() * integrated
        if not torch.isfinite(attribution).all():
            return {"converged": False, "status": "nonfinite_gradients", "diagnostics": diagnostics,
                    "endpoint_logit_difference": endpoint_difference, "attribution": None}
        residual = endpoint_difference - float(attribution.sum().item())
        complete = abs(residual) <= atol + rtol * abs(endpoint_difference)
        change = float((attribution - previous).abs().sum().item()) if previous is not None else None
        l1 = float(attribution.abs().sum().item())
        stable = change is not None and change <= atol + stability * l1
        diagnostics.append({"steps": steps, "completeness_residual": residual, "l1_change": change,
                            "completeness_pass": complete, "stability_pass": stable})
        if complete and stable:
            return {"converged": True, "status": "verified_numerical_convergence", "diagnostics": diagnostics,
                    "endpoint_logit_difference": endpoint_difference, "attribution": attribution}
        if steps == maximum:
            return {"converged": False, "status": "quadrature_limit", "diagnostics": diagnostics,
                    "endpoint_logit_difference": endpoint_difference, "attribution": None}
        previous, steps = attribution, min(2 * steps, maximum)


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
                     "interpretation": "Numerical completeness and stability concern model attributions."}
