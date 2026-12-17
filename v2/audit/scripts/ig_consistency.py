"""Check local consistency of f(alpha) increments against Gauss-Legendre integrals of its path derivative.

Usage: .venv/Scripts/python.exe v2/audit/scripts/ig_consistency.py [run-name] [claim id]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ig_diagnose as d  # noqa: E402, I001  (sets cache paths and sys.path first)

import numpy as np  # noqa: E402
import torch  # noqa: E402


def main():
    selection = d.read_json(d.FOLDER / "selection.json")
    predictor = d.restore(d.FOLDER, d.MANIFEST, "verifier", d.DEVICE, selection["temperatures"]["verifier"])
    documents = d._corpus(d.MANIFEST)
    rows = [r for r in d._rows(d.MANIFEST, "scifact_validation") if r["evidence"]]
    claim = int(sys.argv[2]) if len(sys.argv) > 2 else 22
    row = next(r for r in rows if r["id"] == claim)
    doc = min(map(int, row["evidence"]))
    example = d.Example(row["claim"], 0, str(claim),
                        pair=d.evidence_span(documents[doc], row["evidence"][str(doc)][0]["sentences"]))
    model, inputs, _, _, actual, baseline, target = d.setup(predictor, example)
    delta = actual - baseline
    edges = np.linspace(0, 1, 201)
    nodes, weights = np.polynomial.legendre.leggauss(8)

    def f(a):
        with torch.no_grad():
            return float(model(inputs_embeds=baseline + float(a) * delta, **inputs).logits[0, target])

    def g(a):
        return float((d.gradient(model, inputs, target, baseline + float(a) * delta)[1].double()
                      * delta.double()).sum())

    values = [f(a) for a in edges]
    gaps = []
    for i in range(200):
        a, b = edges[i], edges[i + 1]
        local = sum(w * g(a + (n + 1) * 0.5 * (b - a)) for n, w in zip(nodes, weights, strict=True)) * 0.5 * (b - a)
        gaps.append(values[i + 1] - values[i] - local)
    gaps = np.array(gaps)
    worst = np.argsort(-np.abs(gaps))[:5]
    print(json.dumps({"claim": claim, "endpoint": values[-1] - values[0],
                      "composite_gl8x200_residual": float(gaps.sum()),
                      "max_abs_local_gap": float(np.abs(gaps).max()),
                      "worst_intervals": [[float(edges[i]), float(gaps[i])] for i in worst],
                      "f_at_0_direct_vs_baseline_input": [values[0], f(0.0)]}))


if __name__ == "__main__":
    main()
