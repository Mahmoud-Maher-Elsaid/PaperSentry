"""Read-only integrity audit of STANDARD artifacts. Writes nothing inside the project."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
A = ROOT / "artifacts"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


res = json.loads((A / "metrics/standard/results.json").read_text())
selp = A / "metrics/standard/selection.json"
sel = json.loads(selp.read_text())
print("signature results==selection:", res["signature"] == sel["signature"], res["signature"])
print("selection sha matches:", sha(selp) == res["selection_sha256"])
for n, d in res["predictions"].items():
    print("prediction", n, sha(A / "predictions/standard" / n) == d)
for name, rec in sel["models"].items():
    folder = A / "checkpoints/standard" / name
    if not rec["neural"]:
        print(name, "joblib sha ok:", sha(folder / "baseline.joblib") == rec["model_sha256"])
        continue
    idx = json.loads((folder / "index.json").read_text())
    best = idx["best"]
    print(name, "selection.ckpt==index.best:", rec["checkpoint"] == best,
          "| file sha ok:", sha(folder / best["file"]) == best["sha256"],
          "| index sig==record sig:", idx["signature"] == rec["signature"],
          "| best epoch(hist argmax):", 1 + max(range(len(rec["history"])), key=lambda i: rec["history"][i]["validation_macro_f1"]),
          "| file:", best["file"])
    # selection-time validation equals logged best val F1?
    print("   val macroF1 (selection record)", round(rec["validation"]["macro_f1"], 4),
          "max hist", round(max(h["validation_macro_f1"] for h in rec["history"]), 4))
for n, f in res["data"]["files"].items():
    print("data", n, sha(ROOT / f["path"]) == f["sha256"])

# recompute the experiment signature from current code/data/config (read-only path)
from papersentry.experiment import run_context  # noqa: E402

print("config in results:", json.dumps(res["config"]))
ctx = run_context("standard", res["config"])
print("RECOMPUTED signature:", ctx["signature"])
print("matches results:", ctx["signature"] == res["signature"])
print("matches user fingerprint:", ctx["signature"] == "c283c5785db6102d8ad8a5ebdfc9f850d8f804aad02660946f4c20af295e60c1")
