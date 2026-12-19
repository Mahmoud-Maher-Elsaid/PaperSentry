"""Scripted check of the FINAL_JRV app pipeline on 3 hand-written example claims (no dataset claims)."""

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
runpy.run_path(str(ROOT / "v3" / "final_jrv_run.py"), run_name="not_main")
from final_jrv.pipeline import Pipeline  # noqa: E402

CLAIMS = ["Vitamin D supplementation reduces the risk of respiratory infections.",
          "Smoking has no effect on lung cancer incidence.",
          "Aspirin use is associated with a lower risk of colorectal cancer."]
pipe = Pipeline(sys.argv[1] if len(sys.argv) > 1 else None)
for claim in CLAIMS:
    docs = pipe.verify(claim)
    assert docs and all(d["label"] in ("SUPPORT", "CONTRADICT", "NEI") for d in docs)
    print(claim[:60], "->", [(d["doc_id"], d["label"], round(d["confidence"], 2), d["rationale"]) for d in docs])
print("app pipeline check passed")
