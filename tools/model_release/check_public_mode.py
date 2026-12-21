"""Check the demo's public-bundle mode against the frozen system (D-062). No reserve claim is read.

  --make-fixture   (author's machine, frozen files present) write tests/fixtures/public_bundle_expected.json:
                   50 development claims (CV training pool, first by id) with their frozen top-20 retrieval pools
                   (v3/runs/FINAL_JRV/pools.json) and, for the 3 demo claims of the earlier Streamlit checks, the
                   frozen Pipeline's decisions (doc, label, rationale, confidence) on CPU and CUDA.
  (default)        compare the public mode with the fixture: rebuilt hybrid retrieval top-20 == frozen pools for the
                   50 claims; PublicPipeline decisions == fixture for the 3 demo claims (confidence to 1e-12).
  --device cpu|cuda  retrieval and verification device (default cpu).
Writes the JSON result to the path after --out (default .tmp/hub_build/public_mode_check.json).
"""

import json
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "public_bundle_expected.json"
DEVICE = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cpu"
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else \
    ROOT / ".tmp" / "hub_build" / f"public_mode_check_{DEVICE}.json"
for rel in ("src", "v2/src", "v3/src", "demo"):
    sys.path.insert(0, str(ROOT / rel))


def decisions(pipe, claim: str) -> list[dict]:
    return [{"doc_id": d["doc_id"], "label": d["label"], "rationale": d["rationale"], "confidence": d["confidence"]}
            for d in pipe.verify(claim)]


def make_fixture() -> dict:
    runpy.run_path(str(ROOT / "v3" / "final_jrv_run.py"), run_name="not_main")
    from final_jrv import orchestrate
    from final_jrv.pipeline import Pipeline
    from papersentry_v3.data import fold_data

    pools = orchestrate.pools()
    seen, rows = set(), []
    for fold in range(5):
        for r in fold_data(fold, "A").held:
            if r["id"] in pools and r["id"] not in seen:
                seen.add(r["id"])
                rows.append(r)
    rows = sorted(rows, key=lambda r: r["id"])[:50]
    demo = [r for r in fold_data(0, "A").held if r["evidence"]][:3]
    import torch

    pipes = {"cpu": Pipeline("cpu")} | ({"cuda": Pipeline("cuda")} if torch.cuda.is_available() else {})
    value = {"note": "Development claims from the SciFact train split (CV training pool; the sealed reserve is "
                     "excluded by construction). Claim text: SciFact, CC BY 4.0 (upstream LICENSE.md). Frozen "
                     "retrieval pools from v3/runs/FINAL_JRV/pools.json (depth 20). Demo decisions from the frozen "
                     "Pipeline, per device (CUDA uses bf16 autocast, as in evaluation).",
             "retrieval": [{"id": r["id"], "claim": r["claim"], "pool": pools[r["id"]]} for r in rows],
             "demo": [{"id": r["id"], "claim": r["claim"], **{f"decisions_{dev}": decisions(p, r["claim"]) for dev, p in pipes.items()}} for r in demo]}
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8", newline="\n")
    return {"retrieval_claims": len(rows), "demo_claims": [r["id"] for r in demo]}


def check() -> dict:
    import public_bundle

    fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
    st = public_bundle.status()
    if not st["available"]:
        return {"ok": False, "problems": st["problems"]}
    pipe = public_bundle.public_pipeline(DEVICE)
    depth = len(fx["retrieval"][0]["pool"])
    top20 = top3 = 0
    first_diff = None
    for item in fx["retrieval"]:
        got = [h.doc_id for h in pipe.retriever.search(item["claim"], depth)]
        top20 += got == item["pool"]
        top3 += got[:3] == item["pool"][:3]
        if got != item["pool"] and first_diff is None:
            first_diff = {"id": item["id"], "expected": item["pool"], "got": got}
    demo = []
    for item in fx["demo"]:
        want = item[f"decisions_{DEVICE}"]
        got = decisions(pipe, item["claim"])
        same = len(got) == len(want) and all(
            (a["doc_id"], a["label"], a["rationale"]) == (b["doc_id"], b["label"], b["rationale"])
            and abs(a["confidence"] - b["confidence"]) <= 1e-12 for a, b in zip(got, want))
        demo.append({"id": item["id"], "equal": same,
                     "max_conf_diff": max(abs(a["confidence"] - b["confidence"])
                                          for a, b in zip(got, want))})
    n = len(fx["retrieval"])
    return {"device": DEVICE, "repo_id": st["repo_id"], "revision": st["revision"],
            "retrieval": {"claims": n, "top20_equal": top20, "top3_equal": top3, "first_difference": first_diff},
            "demo": demo, "ok": top20 == n and all(d["equal"] for d in demo)}


if __name__ == "__main__":
    result = make_fixture() if "--make-fixture" in sys.argv else check()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    sys.exit(0 if result.get("ok", True) else 1)
