"""Equivalence proof for the published FINAL_JRV bundle (D-062). Reads frozen files; writes ONLY the JSON report
given (default .tmp/hub_build/equivalence.json). No reserve claim is read: claims come from the CV training pool
(fold_data, which excludes the sealed reserve), candidates from the frozen retrieval pools (v3/runs/FINAL_JRV/
pools.json).

(1) every tensor of model.safetensors equals the frozen best.pt tensor (torch.equal, same dtype, same key set);
(2) the bundle tokenizer gives the same token IDs as the frozen SciBERT snapshot tokenizer on every corpus title and
    sentence and every pool claim;
(3) frozen path (final_jrv.train.load_model + final_jrv.train.infer + final_jrv.decide.aggregate_abstract, exactly
    as Pipeline) vs bundle path (inference.py) on N development claims x top-5 frozen pool candidates: label logits
    and rationale probabilities bit-identical, decisions (label, rationale, confidence) equal; on CPU and on CUDA;
(4) the saved demo outputs printed in notebooks/PaperSentry_Final.ipynb (first development claims of fold 0, CUDA)
    are reproduced by the bundle: labels, rationale indices, confidences and rationale P to the printed 2 decimals.
Usage: python tools/model_release/equivalence.py [bundle_dir] [report.json] [--claims 50]
"""

import importlib.util
import json
import re
import runpy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
args = [a for a in sys.argv[1:] if not a.startswith("--")]
BUNDLE = Path(args[0]) if args else ROOT / ".tmp" / "hub_build" / "bundle"
REPORT = Path(args[1]) if len(args) > 1 else ROOT / ".tmp" / "hub_build" / "equivalence.json"
N = int(sys.argv[sys.argv.index("--claims") + 1]) if "--claims" in sys.argv else 50
TOP = 5


def bundle_module():
    spec = importlib.util.spec_from_file_location("bundle_inference", BUNDLE / "inference.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tensors() -> dict:
    import torch
    from final_jrv.config import read_json
    from safetensors.torch import load_file

    freeze = read_json(ROOT / "v3/results/FINAL_JRV/FREEZE_MANIFEST.json")
    frozen = torch.load(ROOT / freeze["files"]["weights"]["path"], map_location="cpu", weights_only=True)
    pub = load_file(str(BUNDLE / "model.safetensors"))
    unequal = [k for k in frozen if k in pub and not (frozen[k].dtype == pub[k].dtype and torch.equal(frozen[k], pub[k]))]
    return {"frozen_tensors": len(frozen), "bundle_tensors": len(pub), "missing": sorted(set(frozen) - set(pub)),
            "unexpected": sorted(set(pub) - set(frozen)), "unequal": unequal,
            "dtypes": sorted({str(v.dtype) for v in pub.values()}),
            "ok": not unequal and set(frozen) == set(pub)}


def tokenizers(documents, rows) -> dict:
    from final_jrv import orchestrate
    from transformers import AutoTokenizer

    frozen = orchestrate.tokenizer()
    pub = AutoTokenizer.from_pretrained(str(BUNDLE), local_files_only=True)
    texts = [r["claim"] for r in rows] + [t for d in documents.values() for t in [d["title"], *d["abstract"]]]
    a = frozen(texts, add_special_tokens=False)["input_ids"]
    b = pub(texts, add_special_tokens=False)["input_ids"]
    diff = sum(x != y for x, y in zip(a, b, strict=True))
    ids_ok = (frozen.cls_token_id, frozen.sep_token_id, frozen.pad_token_id) == (pub.cls_token_id, pub.sep_token_id,
                                                                                 pub.pad_token_id)
    return {"texts": len(texts), "different": diff, "classes": [type(frozen).__name__, type(pub).__name__],
            "special_ids_equal": ids_ok, "ok": diff == 0 and ids_ok}


def paths(device_name: str, rows, pools, documents, mod) -> dict:
    import torch
    from final_jrv import orchestrate
    from final_jrv.config import read_json
    from final_jrv.data import Encoder
    from final_jrv.decide import aggregate_abstract
    from final_jrv.train import infer, load_model

    freeze = read_json(ROOT / "v3/results/FINAL_JRV/FREEZE_MANIFEST.json")
    d = freeze["decision"]
    device = torch.device(device_name)
    tok = orchestrate.tokenizer()
    pre = freeze["preprocessing"]
    enc = Encoder(tok, pre["max_len"], pre["input"]["claim_max_tokens"], pre["input"]["title_max_tokens"])
    frozen = load_model((ROOT / freeze["files"]["weights"]["path"]).parent, device, True)
    pub = mod.load(BUNDLE, device_name)
    attn = [frozen.encoder.config._attn_implementation, pub.model.encoder.config._attn_implementation]
    assert pub.decision == {k: d[k] for k in ("temperature", "tau_label", "tau_rat", "k")}
    pairs = logits_equal = rat_equal = dec_equal = 0
    max_abs = 0.0
    first_bad = None
    for r in rows:
        for doc in pools[r["id"]][:TOP]:
            doc_row = documents[doc]
            encoded = enc.windows(r["claim"], doc_row["title"], doc_row["abstract"])
            wf = infer(frozen, {(0, doc): encoded}, [(0, doc)], device, tok.pad_token_id,
                       device.type == "cuda")[(0, doc)]
            wb = pub.windows(r["claim"], doc_row["title"], doc_row["abstract"])
            pairs += 1
            le = len(wf) == len(wb) and all(a[0] == b[0] and np.array_equal(a[1], b[1]) for a, b in zip(wf, wb))
            re_ = len(wf) == len(wb) and all(np.array_equal(a[2], b[2]) for a, b in zip(wf, wb))
            if len(wf) == len(wb):
                max_abs = max([max_abs] + [float(np.max(np.abs(a[1] - b[1]))) for a, b in zip(wf, wb)])
            df = aggregate_abstract(wf, d["temperature"], d["tau_label"], d["tau_rat"])
            db = mod.aggregate_abstract(wb, d["temperature"], d["tau_label"], d["tau_rat"])
            de = (df.label, df.sentences, df.confidence, df.conflict) == (db.label, db.sentences, db.confidence,
                                                                         db.conflict)
            logits_equal += le
            rat_equal += re_
            dec_equal += de
            if not (le and re_ and de) and first_bad is None:
                first_bad = {"pair_index": pairs - 1, "logits": le, "rationale": re_, "decision": de}
    return {"device": device_name, "attn_implementation": attn, "claims": len(rows), "pairs": pairs,
            "logits_bit_identical": logits_equal, "rationale_probs_bit_identical": rat_equal,
            "decisions_equal": dec_equal, "max_abs_logit_diff": max_abs, "first_mismatch": first_bad,
            "ok": logits_equal == rat_equal == dec_equal == pairs}


def saved_demo(mod) -> dict:
    """Parse the printed demo outputs of the executed Final notebook and reproduce them with the bundle (CUDA)."""
    import torch
    from final_jrv.pipeline import Pipeline
    from papersentry_v3.data import fold_data

    nb = json.loads((ROOT / "notebooks/PaperSentry_Final.ipynb").read_text(encoding="utf-8"))
    cell = next(c for c in nb["cells"] if c["cell_type"] == "code" and "pipe = Pipeline()" in "".join(c["source"]))
    text = "".join("".join(o.get("text", [])) for o in cell["outputs"] if o.get("output_type") == "stream")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stored_device = re.search(r"device: (\w+)", text).group(1)
    blocks = text.split("\nclaim: ")[1:]
    pipe = Pipeline(device)
    pub = mod.load(BUNDLE, device)
    held = [r for r in fold_data(0, "A").held if r["evidence"]]
    results = []
    for block, r in zip(blocks, held, strict=False):
        assert r["claim"].startswith(block.split("\n")[0][:150].rstrip()), "claim order differs from the notebook"
        stored = re.findall(r"rank (\d) doc (\d+): (\w+) \(confidence ([\d.]+)\), rationale \[([\d, ]*)\]", block)
        stored_p = {int(i): p for i, p in re.findall(r"rationale sentence (\d+) \(P = ([\d.]+)\)", block)}
        hits = pipe.retriever.search(r["claim"], pipe.decision["k"])
        ok = len(hits) == len(stored)
        for (rank, doc, label, conf, rat), hit in zip(stored, hits, strict=False):
            d = pipe.documents[hit.doc_id]
            out = pub.verify_abstract(r["claim"], d["title"], d["abstract"])
            rat_ids = [int(x) for x in rat.split(",") if x.strip()]
            ok &= int(doc) == hit.doc_id and out["label"] == label and out["rationale"] == rat_ids
            ok &= f"{out['confidence']:.2f}" == conf
            if rank == "1":
                ok &= all(f"{out['sentence_probabilities'][i]:.2f}" == p for i, p in stored_p.items())
        results.append({"claim_index_in_fold0_held": len(results), "abstracts": len(stored), "reproduced": bool(ok)})
    return {"stored_device": stored_device, "device": device, "claims": results,
            "ok": bool(results) and all(x["reproduced"] for x in results)}


def main():
    runpy.run_path(str(ROOT / "v3" / "final_jrv_run.py"), run_name="not_main")
    import torch
    from final_jrv import orchestrate
    from papersentry_v3.data import fold_data

    mod = bundle_module()
    documents = orchestrate.documents()
    pools = orchestrate.pools()
    # development claims: CV training pool only (sealed reserve excluded by construction), deterministic order
    seen, rows = set(), []
    for fold in range(5):
        for r in fold_data(fold, "A").held:
            if r["id"] not in seen and r["id"] in pools:
                seen.add(r["id"])
                rows.append(r)
    assert len(pools) == 658
    rows = sorted(rows, key=lambda r: r["id"])[:N]
    report = {"bundle": str(BUNDLE.relative_to(ROOT)) if BUNDLE.is_relative_to(ROOT) else str(BUNDLE),
              "claims_source": "fold_data held-out claims (CV training pool, reserve excluded); first N by id",
              "candidates_source": "v3/runs/FINAL_JRV/pools.json (frozen hybrid retrieval, depth 20), top 5",
              "tensors": tensors(), "tokenizer": tokenizers(documents, rows)}
    report["cpu"] = paths("cpu", rows, pools, documents, mod)
    if torch.cuda.is_available():
        report["cuda"] = paths("cuda", rows, pools, documents, mod)
    report["saved_demo_outputs"] = saved_demo(mod)
    report["ok"] = all(report[k]["ok"] for k in ("tensors", "tokenizer", "cpu", "saved_demo_outputs")) and \
        report.get("cuda", {"ok": True})["ok"]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
