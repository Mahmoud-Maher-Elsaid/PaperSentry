"""Validate the adaptive IG against an independent uniform composite reference (numbers only).

Usage: .venv/Scripts/python.exe v2/audit/scripts/ig_validate.py [run-name] [n-claims]
Internal validation claims with annotated rationales only; the first n by file order (claim 22 first).
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ig_diagnose as d  # noqa: E402, I001  (sets cache paths and sys.path first)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from papersentry_v2_ig import integrate  # noqa: E402


def reference(model, inputs, target, baseline, delta, panels=256, order=8):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    total = torch.zeros_like(delta, dtype=torch.float64)
    edges = np.linspace(0, 1, panels + 1)
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        for n, w in zip(nodes, weights, strict=True):
            _, grad = d.gradient(model, inputs, target, baseline + float(a + (n + 1) * 0.5 * (b - a)) * delta)
            total += grad.double() * (w * 0.5 * (b - a))
    return delta.double() * total


def main():
    selection = d.read_json(d.FOLDER / "selection.json")
    predictor = d.restore(d.FOLDER, d.MANIFEST, "verifier", d.DEVICE, selection["temperatures"]["verifier"])
    documents = d._corpus(d.MANIFEST)
    rows = [r for r in d._rows(d.MANIFEST, "scifact_validation") if r["evidence"]]
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    chosen = [next(r for r in rows if r["id"] == 22)] + [r for r in rows if r["id"] != 22][:count - 1]
    for row in chosen:
        doc = min(map(int, row["evidence"]))
        example = d.Example(row["claim"], 0, str(row["id"]),
                            pair=d.evidence_span(documents[doc], row["evidence"][str(doc)][0]["sentences"]))
        model, inputs, _, active, actual, baseline, target = d.setup(predictor, example)
        delta = actual - baseline

        def score(e, model=model, inputs=inputs, target=target):
            return model(inputs_embeds=e, **inputs).logits[0, target]

        t = time.perf_counter()
        result = integrate(score, baseline, actual, evaluations=4096)
        seconds = round(time.perf_counter() - t, 1)
        ref = reference(model, inputs, target, baseline, delta)
        ref_tokens = ref[0].sum(-1)[active]
        out = {"claim": row["id"], "status": result["status"], "endpoint": result["endpoint_logit_difference"],
               "evaluations": result["diagnostics"][-1]["evaluations"], "panels": result["diagnostics"][-1]["panels"],
               "within_1024": result["converged"] and result["diagnostics"][-1]["evaluations"] <= 1024,
               "final": {k: result["diagnostics"][-1][k] for k in ("completeness_residual", "l1_change", "l1",
                                                                   "token_l1_change", "token_l1")},
               "reference_residual": result["endpoint_logit_difference"] - float(ref.sum()), "seconds": seconds,
               "diagnostics": result["diagnostics"]}
        if result["attribution"] is not None:
            tokens = result["attribution"][0].sum(-1)[active]
            out["token_rel_error_vs_reference"] = float((tokens - ref_tokens).abs().sum() / ref_tokens.abs().sum())
            out["max_token_error_vs_reference"] = float((tokens - ref_tokens).abs().max())
            out["dim_rel_error_vs_reference"] = float((result["attribution"] - ref).abs().sum() / ref.abs().sum())
            top = lambda v: set(torch.topk(v.abs(), 5).indices.tolist())  # noqa: E731
            out["top5_overlap_with_reference"] = len(top(tokens) & top(ref_tokens))
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
