"""Crash-safe confirmatory evaluation of the frozen system on the sealed internal reserve (D-044).

The repository's seal (papersentry_v3.seal.unseal) is the only way in. It cannot hand out reserve claim text without
the labelled rows (t1_all returns both), so the single-process path is used:
  R1  verify the committed manifest and every hash -> unseal once -> keep ONLY {id, claim} (labels are dropped
      before any model runs) -> retrieve, verify, aggregate -> write predictions.jsonl, fsync, SHA-256 -> write and
      commit reserve/predictions_record.json.
  R2  verify the predictions hash -> read the labels -> score with the official metrics and group bootstrap.
If R2 crashes, rerunning rescoring the SAME hash-verified predictions is allowed and logged. Once the seal has been
opened, new predictions are refused: an R1 crash after unsealing needs a human CONFIRMATORY_REPEAT decision under
the existing seal policy. There is no force or reopen option.
"""

import csv
import json
import os
import subprocess
from datetime import UTC, datetime

from final_jrv import freeze as freeze_mod
from final_jrv.config import RESULTS, ROOT, RUNS, V3, load, read_json, sha256_file, write_json

MANIFEST = freeze_mod.MANIFEST
OUT = RESULTS / "reserve"
RESERVE_NAME = freeze_mod.RESERVE_NAME
METRICS = ("abstract_label_only", "abstract_label_rationale", "sentence_selection", "sentence_selection_label")


class ReserveGuardError(PermissionError):
    pass


# ------------------------------------------------------------------ real accessors (replaced by fakes in tests)
def _access_marker():
    return V3 / "protocol" / "access" / f"{RESERVE_NAME}.json"


def seal_opened() -> bool:
    marker = _access_marker()
    return marker.exists() and bool(read_json(marker)["accesses"])


def reserve_claims() -> list[dict]:
    """Unseal once (decision-log approval + access marker) and return ONLY id and claim text."""
    from papersentry_v3 import seal
    from papersentry_v3.access import RESERVE, t1_all

    seal.unseal(RESERVE_NAME, confirmatory=True)
    ids = seal.sealed_ids(RESERVE)
    return [{"id": r["id"], "claim": r["claim"]} for r in t1_all() if r["id"] in ids]


def reserve_gold() -> list[dict]:
    """Labelled reserve rows for scoring (only after predictions are hashed and recorded)."""
    from papersentry_v3 import seal
    from papersentry_v3.access import RESERVE, t1_all

    ids = seal.sealed_ids(RESERVE)
    return [r for r in t1_all() if r["id"] in ids]


def commit_record(path) -> None:
    rel = path.relative_to(ROOT).as_posix()
    subprocess.run([*freeze_mod.GIT, "add", rel], cwd=ROOT, check=True, capture_output=True)
    subprocess.run([*freeze_mod.GIT, "commit", "-m", "chore(v3): record FINAL_JRV reserve predictions hash before "
                    "scoring\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>", "--", rel],
                   cwd=ROOT, check=True, capture_output=True)


def verify_manifest(source_check: bool = True) -> dict:
    if not MANIFEST.exists():
        raise ReserveGuardError("No freeze manifest: freeze the final system first.")
    m = read_json(MANIFEST)
    rel = MANIFEST.relative_to(ROOT).as_posix() if MANIFEST.is_relative_to(ROOT) else str(MANIFEST)
    tracked = subprocess.run([*freeze_mod.GIT, "ls-files", "--error-unmatch", rel], cwd=ROOT,
                             capture_output=True).returncode == 0
    clean = subprocess.run([*freeze_mod.GIT, "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT).returncode == 0
    if not (tracked and clean):
        raise ReserveGuardError("The freeze manifest must be committed and unmodified before the reserve is opened.")
    for name, item in m["files"].items():
        if sha256_file(ROOT / item["path"]) != item["sha256"]:
            raise ReserveGuardError(f"Hash mismatch for frozen file {name}.")
    if "config" in m and sha256_file(ROOT / m["config"]["path"]) != m["config"]["sha256"]:
        raise ReserveGuardError("Config hash mismatch.")
    if source_check and "source_sha256" in m and freeze_mod.source_hashes() != m["source_sha256"]:
        raise ReserveGuardError("Source hash mismatch: code changed after the freeze.")
    if "retrieval" in m:
        from papersentry_v3.retrieval import index_signature

        if index_signature() != m["retrieval"]["index_signature"]:
            raise ReserveGuardError("Retriever artifact signature mismatch.")
    return m


def verify_manifest_mini() -> dict:
    """Miniature dry run only: the same hash checks without the git-commit requirement."""
    m = read_json(MANIFEST)
    for name, item in m["files"].items():
        if sha256_file(ROOT / item["path"]) != item["sha256"]:
            raise ReserveGuardError(f"Hash mismatch for frozen file {name}.")
    if freeze_mod.source_hashes() != m["source_sha256"]:
        raise ReserveGuardError("Source hash mismatch: code changed after the freeze.")
    return m


# ------------------------------------------------------------------ R1 / R2
def predict_reserve(m: dict, rows: list[dict]) -> list[dict]:
    """Retrieve -> verify -> aggregate_abstract for claims given as {id, claim} only. Returns prediction records."""
    from final_jrv import orchestrate
    from final_jrv.baseline_e1 import as_joint_scores, e1_frozen_predictions, e1_scores
    from final_jrv.evaluate import decisions

    cfg = load()
    depth = max(cfg["retrieval"]["k_grid"])
    ret = orchestrate.retriever()
    pools = {r["id"]: [h.doc_id for h in ret.search(r["claim"], cfg["retrieval"]["pool_depth"])] for r in rows}
    docs, dev = orchestrate.documents(), orchestrate.device()
    dec = m["decision"]
    systems = {}
    tier = m["choice"]["tier"]
    ref_fold = m["choice"].get("fold", m["comparators_declared"]["e1_reference_unit"]["fold"])
    e1 = e1_scores(ref_fold, m["seed"], rows, pools, docs, dev, depth)
    e1_cal = read_json(RUNS / "E1_CAL" / f"fold-{ref_fold}" / f"seed-{m['seed']}" / "calib.json")
    systems["e1_tier2"] = decisions(rows, pools, as_joint_scores(e1), e1_cal["temperature"], e1_cal["k"],
                                    e1_cal["tau_label"], e1_cal["tau_rat"])
    frozen = e1_frozen_predictions(rows, pools, e1)
    if tier == 1:
        from final_jrv.train import Context, infer, load_model

        ctx = Context(docs, pools, {}, orchestrate.tokenizer(), m["preprocessing"]["max_len"])
        cand = cfg["candidates"][m["choice"]["candidate"]]
        model = load_model((ROOT / m["files"]["weights"]["path"]).parent, dev, cand["rationale_lambda"] > 0)
        scores = infer(model, ctx.encoded, ctx.eval_keys(rows, depth), dev, ctx.tokenizer.pad_token_id,
                       dev.type == "cuda")
        systems["final"] = decisions(rows, pools, scores, dec["temperature"], dec["k"], dec["tau_label"],
                                     dec["tau_rat"])
    elif tier == 2:
        systems["final"] = systems["e1_tier2"]
    out = []
    for r in rows:
        for rank, d in enumerate(pools[r["id"]][:depth]):
            rec = {"claim_id": r["id"], "doc_id": d, "rank": rank + 1,
                   "e1_frozen": frozen[r["id"]][d] if rank < 3 else None}
            for name, made in systems.items():
                x = made.get((r["id"], d))
                rec[name] = None if x is None else {"label": x.label, "sentences": x.sentences,
                                                    "confidence": round(x.confidence, 6)}
            if tier == 3:
                rec["final"] = rec["e1_frozen"]
            out.append(rec)
    return out


def write_predictions(path, records: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    return sha256_file(path)


def score_reserve(records: list[dict], gold_rows: list[dict], manifest_sha: str, log) -> dict:
    from final_jrv.evaluate import abstract_calibration, group_bootstrap, per_claim_counts, retrieval_recall, score

    cfg = load()
    groups = read_json(V3 / "protocol" / "groups.json")
    assignment = {int(k): v for k, v in groups[cfg["protocol"]]["assignment"].items()}
    rows = [r for r in gold_rows if any(rec["claim_id"] == r["id"] for rec in records)]
    gold_ids = {r["id"] for r in gold_rows}
    if {rec["claim_id"] for rec in records} - gold_ids:
        raise ReserveGuardError("Predictions reference claims outside the reserve.")

    def as_pred(name):
        out = {r["id"]: {} for r in rows}
        for rec in records:
            if rec.get(name):
                out[rec["claim_id"]][rec["doc_id"]] = {"label": rec[name]["label"],
                                                       "sentences": rec[name]["sentences"]}
        return out

    from final_jrv.data import eval_label, gold_index

    preds = {n: as_pred(n) for n in ("final", "e1_frozen", "e1_tier2")}
    res = {n: score(rows, p) for n, p in preds.items()}
    pcs = {n: per_claim_counts(rows, p) for n, p in preds.items()}
    kw = {"resamples": cfg["bootstrap"]["resamples"], "seed": cfg["bootstrap"]["seed"]}
    by_claim = {r["id"]: r for r in rows}
    confusion = [[0] * 3 for _ in range(3)]
    nonev = nonev_nei = 0
    confs, correct = [], []
    labels = ["NEI", "SUPPORT", "CONTRADICT"]
    for rec in records:
        if not rec.get("final") or rec["claim_id"] not in by_claim:
            continue
        r = by_claim[rec["claim_id"]]
        y, p = eval_label(r, rec["doc_id"]), labels.index(rec["final"]["label"])
        confusion[y][p] += 1
        if rec["doc_id"] not in gold_index(r):
            nonev += 1
            nonev_nei += p == 0
        if rec["final"].get("confidence") is not None:
            confs.append(rec["final"]["confidence"])
            correct.append(float(y == p))
    import numpy as np

    pools = {}
    for rec in sorted(records, key=lambda x: (x["claim_id"], x["rank"])):
        pools.setdefault(rec["claim_id"], []).append(rec["doc_id"])
    final = {m: res["final"][m] for m in METRICS}
    final["retrieval"] = retrieval_recall(rows, pools, ks=(1, 3, 5))
    final["pairs"] = {"confusion_rows_gold_cols_pred": confusion, "nei_detection_on_non_evidence":
                      nonev_nei / max(1, nonev), **(abstract_calibration(np.array(confs), np.array(correct))
                                                    if confs else {})}
    return {"manifest_sha256": manifest_sha, "claims": len(rows), "final": final,
            "final_ci": {m: group_bootstrap(pcs["final"], assignment, metric=m, **kw) for m in METRICS},
            "comparators": {n: {m: res[n][m] for m in ("abstract_label_only", "abstract_label_rationale")}
                            for n in ("e1_frozen", "e1_tier2")},
            "delta_final_minus_e1_frozen": group_bootstrap(pcs["final"], assignment, other=pcs["e1_frozen"], **kw),
            "delta_final_minus_e1_tier2": group_bootstrap(pcs["final"], assignment, other=pcs["e1_tier2"], **kw)}


def run(log, *, claims_fn=None, gold_fn=None, predict_fn=None, commit_fn=None, opened_fn=None,
        verify_fn=None) -> dict:
    claims_fn, gold_fn = claims_fn or reserve_claims, gold_fn or reserve_gold
    predict_fn, commit_fn = predict_fn or predict_reserve, commit_fn or commit_record
    opened_fn, verify_fn = opened_fn or seal_opened, verify_fn or verify_manifest
    if (OUT / "metrics.json").exists():
        raise ReserveGuardError("The reserve has already been scored; it is never reopened.")
    m = verify_fn()
    record_path, pred_path = OUT / "predictions_record.json", OUT / "predictions.jsonl"
    if record_path.exists():
        record = read_json(record_path)
        if not pred_path.exists() or sha256_file(pred_path) != record["predictions_sha256"]:
            raise ReserveGuardError("Recorded reserve predictions are missing or altered; re-prediction is refused.")
        log("evaluate: R2 rescoring from the recorded, hash-verified predictions (logged rescoring)")
        _append(OUT / "scoring_record.json", {"event": "rescore", "utc": _now()})
    else:
        if opened_fn():
            raise ReserveGuardError("The reserve seal is already open but no predictions were recorded: new "
                                    "predictions after opening are refused (a human CONFIRMATORY_REPEAT decision "
                                    "is required under the seal policy).")
        rows = claims_fn()                                    # unseal; only id + claim text are kept
        if any(set(r) - {"id", "claim"} for r in rows):
            raise ReserveGuardError("R1 received fields other than id and claim.")
        log(f"evaluate: R1 predicting {len(rows)} reserve claims (labels not read)")
        records = predict_fn(m, rows)
        digest_hex = write_predictions(pred_path, records)
        record = {"predictions_sha256": digest_hex, "records": len(records), "claims": len(rows),
                  "manifest_sha256": sha256_file(MANIFEST), "written_utc": _now()}
        write_json(record_path, record)
        commit_fn(record_path)
        log(f"evaluate: R1 predictions hashed ({digest_hex[:16]}...) and recorded before any label access")
    records = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines()]
    if sha256_file(pred_path) != record["predictions_sha256"]:
        raise ReserveGuardError("Predictions hash mismatch before scoring.")
    _append(OUT / "scoring_record.json", {"event": "score_start", "utc": _now()})
    gold = gold_fn()
    out = score_reserve(records, gold, record["manifest_sha256"], log)
    out |= {"tier": m["choice"]["tier"], "plan": m["choice"]["plan"],
            "predictions_sha256": record["predictions_sha256"],
            "access_marker": read_json(_access_marker()) if _access_marker().exists() else None}
    with (OUT / "confusion.csv").open("w", newline="", encoding="utf-8") as handle:
        w = csv.writer(handle)
        w.writerow(["gold\\pred", "NEI", "SUPPORT", "CONTRADICT"])
        for name, row in zip(("NEI", "SUPPORT", "CONTRADICT"), out["final"]["pairs"]["confusion_rows_gold_cols_pred"],
                             strict=True):
            w.writerow([name, *row])
    write_json(OUT / "metrics.json", out)
    _append(OUT / "scoring_record.json", {"event": "scored", "utc": _now()})
    f = out["final"]["abstract_label_only"]
    log(f"evaluate: reserve abstract label-only F1 {f['f1']:.4f} (P {f['precision']:.4f}, R {f['recall']:.4f}), "
        f"CI {out['final_ci']['abstract_label_only']['ci95']}")
    return out


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _append(path, event: dict) -> None:
    events = read_json(path) if path.exists() else []
    write_json(path, [*events, event])
