"""Diagnose V2 Integrated Gradients on the V2 best verifier using internal validation claims only.

Usage (from the project root):
    .venv/Scripts/python.exe v2/audit/scripts/ig_diagnose.py [run-name] [claim ids...]

Emits numbers only (no claim or token text) as JSON lines.
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
V2 = ROOT / "v2"
for _name, _relative in {"TEMP": "tmp", "TMP": "tmp", "TMPDIR": "tmp", "HF_HOME": "hf", "TORCH_HOME": "torch",
                         "CUDA_CACHE_PATH": "cuda", "XDG_CACHE_HOME": "."}.items():
    (V2 / ".cache" / _relative).mkdir(parents=True, exist_ok=True)
    os.environ[_name] = str(V2 / ".cache" / _relative)
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
sys.path[:0] = [str(V2 / "src"), str(ROOT / "src")]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from papersentry_v2.inputs import evidence_span  # noqa: E402
from papersentry_v2.training import restore  # noqa: E402
from papersentry_v2.workflow import _corpus, _rows  # noqa: E402

from papersentry.models.examples import Example  # noqa: E402
from papersentry.utils.paths import read_json  # noqa: E402

RUN = sys.argv[1] if len(sys.argv) > 1 else "followup-01"
FOLDER = V2 / "runs" / RUN
MANIFEST = read_json(FOLDER / "manifest.json")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup(predictor, example):
    model, tokenizer = predictor.model.eval(), predictor.collator.tokenizer
    inputs, _ = predictor.collator([example])
    inputs = {k: v.to(predictor.device) for k, v in inputs.items()}
    ids = inputs.pop("input_ids")
    active = [i for i, t in enumerate(ids[0].tolist()) if t not in tokenizer.all_special_ids]
    base = ids.clone()
    base[:, active] = tokenizer.mask_token_id
    with torch.no_grad():
        actual = model.get_input_embeddings()(ids).float()
        baseline = model.get_input_embeddings()(base).float()
        target = int(model(inputs_embeds=actual, **inputs).logits[0].argmax())
    return model, inputs, ids, active, actual, baseline, target


def gradient(model, inputs, target, point):
    point = point.detach().requires_grad_(True)
    value = model(inputs_embeds=point, **inputs).logits[0, target]
    grad, = torch.autograd.grad(value, point)
    return float(value), grad


def quadrature(model, inputs, target, baseline, delta, steps):
    nodes, weights = np.polynomial.legendre.leggauss(steps)
    total = torch.zeros_like(delta, dtype=torch.float64)
    for node, weight in zip(nodes, weights, strict=True):
        _, grad = gradient(model, inputs, target, baseline + ((node + 1) * 0.5) * delta)
        total += grad.double() * (weight * 0.5)
    return delta.double() * total


def diagnose(predictor, example, claim):
    model, inputs, ids, active, actual, baseline, target = setup(predictor, example)
    delta = actual - baseline
    report = {"claim": claim, "device": DEVICE.type, "seq_len": int(ids.shape[1]), "active_tokens": len(active),
              "truncated": int(ids.shape[1]) >= predictor.collator.max_length, "target": target,
              "model_training_flag": model.training,
              "modules_in_training_mode": sum(m.training for m in model.modules()),
              "attn_implementation": getattr(model.config, "_attn_implementation", None),
              "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
              "special_delta_l1": float(delta[0, [i for i in range(ids.shape[1]) if i not in active]].abs().sum())}
    with torch.no_grad():
        f1, f0 = (float(model(inputs_embeds=x, **inputs).logits[0, target]) for x in (actual, baseline))
    report["endpoint"] = f1 - f0
    # Repeatability: identical point evaluated twice (dropout or nondeterminism would show here).
    mid = baseline + 0.37 * delta
    v1, g1 = gradient(model, inputs, target, mid)
    v2, g2 = gradient(model, inputs, target, mid)
    report["repeat_value_diff"] = abs(v1 - v2)
    report["repeat_grad_maxdiff"] = float((g1 - g2).abs().max())
    # Precision: float32 vs float64 CPU at the same point.
    cpu64 = model.to("cpu", torch.float64)
    cpu_in = {k: v.cpu() for k, v in inputs.items()}
    _, g64 = gradient(cpu64, cpu_in, target, mid.cpu().double())
    model.to(DEVICE, torch.float32)
    report["fp32_vs_fp64_path_derivative"] = [float((g1.cpu().double() * delta.cpu().double()).sum()),
                                              float((g64 * delta.cpu().double()).sum())]
    # Path profile on a uniform grid: f(alpha) and its directional derivative g(alpha) = grad . delta.
    alphas = np.linspace(0.0, 1.0, 401)
    f, g = [], []
    for a in alphas:
        value, grad = gradient(model, inputs, target, baseline + float(a) * delta)
        f.append(value)
        g.append(float((grad.double() * delta.double()).sum()))
    f, g = np.array(f), np.array(g)
    step = alphas[1] - alphas[0]
    simpson = step / 3 * (g[0] + g[-1] + 4 * g[1:-1:2].sum() + 2 * g[2:-1:2].sum())
    report["path"] = {"simpson_401_residual": report["endpoint"] - simpson,
                      "max_abs_g": float(np.abs(g).max()), "argmax_alpha": float(alphas[np.abs(g).argmax()]),
                      "mean_abs_g": float(np.abs(g).mean()),
                      "g_total_variation": float(np.abs(np.diff(g)).sum()),
                      "g_sign_changes": int((np.diff(np.sign(g)) != 0).sum()),
                      "largest_f_jump": float(np.abs(np.diff(f)).max()),
                      "f_monotone_fraction": float((np.diff(f) * np.sign(f[-1] - f[0]) >= 0).mean()),
                      "g_coarse": [round(x, 3) for x in g[::25].tolist()]}
    # Quadrature ladder with dimension-level and token-level stability side by side.
    ladder, previous = [], None
    for steps in (16, 32, 64, 128, 256, 512, 1024):
        t = time.perf_counter()
        attribution = quadrature(model, inputs, target, baseline, delta, steps)
        tokens = attribution[0].sum(-1)
        row = {"steps": steps, "residual": report["endpoint"] - float(attribution.sum()),
               "dim_l1": float(attribution.abs().sum()), "token_l1": float(tokens.abs().sum()),
               "seconds": round(time.perf_counter() - t, 1)}
        if previous is not None:
            row["dim_change"] = float((attribution - previous).abs().sum())
            row["token_change"] = float((tokens - previous[0].sum(-1)).abs().sum())
            row["dim_rel"] = row["dim_change"] / row["dim_l1"]
            row["token_rel"] = row["token_change"] / row["token_l1"]
        ladder.append(row)
        previous = attribution
    report["ladder"] = ladder
    return report


def main():
    selection = read_json(FOLDER / "selection.json")
    predictor = restore(FOLDER, MANIFEST, "verifier", DEVICE, selection["temperatures"]["verifier"])
    documents = _corpus(MANIFEST)
    rows = [r for r in _rows(MANIFEST, "scifact_validation") if r["evidence"]]
    wanted = [int(x) for x in sys.argv[2:]] or [22] + [r["id"] for r in rows if r["id"] != 22][:7]
    for claim in wanted:
        row = next(r for r in rows if r["id"] == claim)
        doc = min(map(int, row["evidence"]))
        idx = row["evidence"][str(doc)][0]["sentences"]
        example = Example(row["claim"], 0, str(claim), pair=evidence_span(documents[doc], idx))
        print(json.dumps(diagnose(predictor, example, claim)), flush=True)


if __name__ == "__main__":
    main()
