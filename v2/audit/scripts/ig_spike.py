"""Localize the sharp interior feature of the mask-baseline IG path (numbers only, internal validation claims).

Usage: .venv/Scripts/python.exe v2/audit/scripts/ig_spike.py [run-name] [claim ids...]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ig_diagnose as d  # noqa: E402, I001  (sets cache paths and sys.path first)

import numpy as np  # noqa: E402
import torch  # noqa: E402


def probe(predictor, example, claim):
    model, inputs, ids, active, actual, baseline, target = d.setup(predictor, example)
    delta = actual - baseline
    bert = model.bert
    position = bert.embeddings.position_embeddings(torch.arange(ids.shape[1], device=ids.device))[None]
    segment = bert.embeddings.token_type_embeddings(inputs["token_type_ids"])
    out = {"claim": claim}
    # Pre-LayerNorm embedding std per active token along the path: LayerNorm divides by it.
    alphas = np.linspace(0, 1, 2001)
    stds = []
    with torch.no_grad():
        for a in alphas:
            x = baseline + float(a) * delta + position + segment
            stds.append(x[0, active].std(-1, unbiased=False).cpu().numpy())
    stds = np.stack(stds)
    endpoint_std = np.minimum(stds[0], stds[-1])
    ratio = stds.min(0) / endpoint_std
    worst = int(ratio.argmin())
    out["embedding_std"] = {"median_min_over_endpoint": float(np.median(ratio)), "min_ratio": float(ratio.min()),
                            "alpha_of_min_median": float(np.median(alphas[stds.argmin(0)])),
                            "min_std_worst_token": float(stds[:, worst].min()),
                            "endpoint_std_worst_token": float(endpoint_std[worst])}
    # Fine grid around the spike of g(alpha) = grad . delta.
    coarse = np.linspace(0.4, 0.8, 161)
    g = [float((d.gradient(model, inputs, target, baseline + float(a) * delta)[1].double() * delta.double()).sum())
         for a in coarse]
    centre = float(coarse[int(np.abs(g).argmax())])
    fine = np.linspace(centre - 0.01, centre + 0.01, 401)
    gf = np.array([float((d.gradient(model, inputs, target, baseline + float(a) * delta)[1].double()
                          * delta.double()).sum()) for a in fine])
    half = np.abs(gf) >= 0.5 * np.abs(gf).max()
    out["spike"] = {"centre": float(fine[np.abs(gf).argmax()]), "peak": float(gf[np.abs(gf).argmax()]),
                    "fwhm": float(fine[half][-1] - fine[half][0]),
                    "max_relative_second_difference": float(np.abs(np.diff(gf, 2)).max() / np.abs(gf).max()),
                    "fine_step": float(fine[1] - fine[0])}
    return out


def main():
    selection = d.read_json(d.FOLDER / "selection.json")
    predictor = d.restore(d.FOLDER, d.MANIFEST, "verifier", d.DEVICE, selection["temperatures"]["verifier"])
    documents = d._corpus(d.MANIFEST)
    rows = [r for r in d._rows(d.MANIFEST, "scifact_validation") if r["evidence"]]
    for claim in [int(x) for x in sys.argv[2:]] or [22, 52, 60]:
        row = next(r for r in rows if r["id"] == claim)
        doc = min(map(int, row["evidence"]))
        idx = row["evidence"][str(doc)][0]["sentences"]
        example = d.Example(row["claim"], 0, str(claim), pair=d.evidence_span(documents[doc], idx))
        print(json.dumps(probe(predictor, example, claim)), flush=True)


if __name__ == "__main__":
    main()
