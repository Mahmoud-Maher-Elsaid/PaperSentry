"""Independent CPU check of V2 Integrated Gradients on the frozen STANDARD verifier (internal validation claim)."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "v2" / "src"), str(ROOT / "src")]

import torch  # noqa: E402
from papersentry_v2.attribution import explain  # noqa: E402
from papersentry_v2.inputs import evidence_span  # noqa: E402

from papersentry.data.schema import corpus  # noqa: E402
from papersentry.models.examples import Example  # noqa: E402
from papersentry.models.neural import NeuralPredictor, build_model  # noqa: E402
from papersentry.training.checkpoint import Checkpoints  # noqa: E402
from papersentry.utils.paths import json_lines  # noqa: E402

torch.set_num_threads(8)
sel = json.loads((ROOT / "artifacts/metrics/standard/selection.json").read_text())
rec = sel["models"]["verifier"]
assets = json.loads((ROOT / "models/assets.json").read_text())
model, collator = build_model(rec["spec"], assets["scientific"]["path"])
state = Checkpoints(ROOT / "artifacts/checkpoints/standard/verifier", rec["signature"]).load("best")
model.load_state_dict(state["model"])
predictor = NeuralPredictor(model, collator, torch.device("cpu"), 12)
docs = corpus(ROOT / "data/raw/scifact/corpus.jsonl")
rows = [r for r in json_lines(ROOT / "data/processed/standard/scifact_validation.jsonl") if r["evidence"]]
for cid in [int(x) for x in sys.argv[1:]] or [306, 22, 52]:
    row = next(r for r in rows if r["id"] == cid)
    doc = min(map(int, row["evidence"]))
    idx = row["evidence"][str(doc)][0]["sentences"]
    ex = Example(row["claim"], 0, str(cid), pair=evidence_span(docs[doc], idx))
    t = time.perf_counter()
    out = explain(predictor, ex)
    print(json.dumps({"claim": cid, "status": out["status"], "target": out["target_index"],
                      "endpoint": out.get("endpoint_logit_difference"), "diagnostics": out["diagnostics"],
                      "n_tokens": len(out["tokens"]),
                      "sum_tokens": sum(t["attribution"] for t in out["tokens"]) if out["tokens"] else None,
                      "seconds": round(time.perf_counter() - t, 1)}))
