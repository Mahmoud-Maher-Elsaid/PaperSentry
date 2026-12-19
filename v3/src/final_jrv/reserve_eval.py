"""One-shot confirmatory evaluation of the frozen system on the sealed internal reserve.

Refuses to run unless the freeze manifest exists, is committed and unmodified, and every hash it lists matches.
Access goes through papersentry_v3.seal.unseal (decision-log approval + access marker; repeats are refused because
no CONFIRMATORY_REPEAT line is ever written). There is deliberately no force/reopen option.
"""

import csv
import json
import subprocess

from final_jrv.config import RESULTS, ROOT, RUNS, V3, load, read_json, sha256_file, write_json
from final_jrv.freeze import GIT, MANIFEST, RESERVE_NAME, source_hashes

OUT = RESULTS / "reserve"


class ReserveGuardError(PermissionError):
    pass


def verify_manifest() -> dict:
    if not MANIFEST.exists():
        raise ReserveGuardError("No freeze manifest: freeze the final system first.")
    m = read_json(MANIFEST)
    rel = MANIFEST.relative_to(ROOT).as_posix()
    tracked = subprocess.run([*GIT, "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True).returncode == 0
    clean = subprocess.run([*GIT, "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT).returncode == 0
    if not (tracked and clean):
        raise ReserveGuardError("The freeze manifest must be committed and unmodified before the reserve is opened.")
    for name, item in m["files"].items():
        if sha256_file(ROOT / item["path"]) != item["sha256"]:
            raise ReserveGuardError(f"Hash mismatch for frozen file {name}.")
    if sha256_file(ROOT / m["config"]["path"]) != m["config"]["sha256"]:
        raise ReserveGuardError("Config hash mismatch.")
    if source_hashes() != m["source_sha256"]:
        raise ReserveGuardError("Source hash mismatch: code changed after the freeze.")
    return m


def run(log) -> dict:
    from papersentry_v3 import seal
    from papersentry_v3.access import RESERVE, t1_all

    from final_jrv import orchestrate
    from final_jrv.evaluate import full_metrics, group_bootstrap, per_claim_counts, score

    if (OUT / "metrics.json").exists():
        raise ReserveGuardError("The reserve has already been evaluated; it is never reopened.")
    m = verify_manifest()
    seal.unseal(RESERVE_NAME, confirmatory=True)        # raises without the decision-log approval or on a repeat
    ids = seal.sealed_ids(RESERVE)
    rows = [r for r in t1_all() if r["id"] in ids]
    cfg = load()
    log(f"evaluate: reserve unsealed once ({len(rows)} claims); frozen Tier {m['choice']['tier']} ({m['choice']['plan']})")
    ret = orchestrate.retriever()
    pools = {r["id"]: [h.doc_id for h in ret.search(r["claim"], cfg["retrieval"]["pool_depth"])] for r in rows}
    docs = orchestrate.documents()
    dev = orchestrate.device()
    groups = read_json(V3 / "protocol" / "groups.json")
    assignment = {int(k): v for k, v in groups[cfg["protocol"]]["assignment"].items()}
    depth = max(cfg["retrieval"]["k_grid"])
    decision = m["decision"]
    systems = {}
    from final_jrv.baseline_e1 import as_joint_scores, e1_frozen_predictions, e1_scores

    if m["choice"]["tier"] == 1:
        from final_jrv.train import Context, infer, load_model

        ctx = Context(docs, pools, assignment, orchestrate.tokenizer(), m["preprocessing"]["max_len"])
        cand = cfg["candidates"][m["choice"]["candidate"]]
        model = load_model((ROOT / m["files"]["weights"]["path"]).parent, dev, cand["rationale_lambda"] > 0)
        keys = ctx.eval_keys(rows, depth)
        scores = infer(model, ctx.encoded, keys, dev, ctx.tokenizer.pad_token_id, dev.type == "cuda")
        metrics, pc, predicted = full_metrics(rows, pools, scores, decision)
        systems["final"] = (metrics, pc, predicted, scores)
        ref_fold = m["comparators_declared"]["e1_reference_unit"]["fold"]
    else:
        ref_fold = m["choice"]["fold"]
    e1 = e1_scores(ref_fold, m["seed"], rows, pools, docs, dev, depth)
    frozen_pred = e1_frozen_predictions(rows, pools, e1)
    e1_res = score(rows, frozen_pred)
    e1_pc = per_claim_counts(rows, frozen_pred)
    e1_calib = read_json(RUNS / "E1_ref" / f"fold-{ref_fold}" / f"seed-{m['seed']}" / "calib.json")
    t2_metrics, t2_pc, t2_pred = full_metrics(rows, pools, as_joint_scores(e1), e1_calib)
    if m["choice"]["tier"] == 2:
        systems["final"] = (t2_metrics, t2_pc, t2_pred, as_joint_scores(e1))
    if m["choice"]["tier"] == 3:
        e1_full, _, _ = full_metrics(rows, pools, as_joint_scores(e1), {"temperature": 1.0, "k": 3, "tau_label": 0.34,
                                                                         "tau_rat": 0.0})
        e1_full |= {k: e1_res[k] for k in ("abstract_label_only", "abstract_label_rationale", "sentence_selection",
                                            "sentence_selection_label")}
        systems["final"] = (e1_full, e1_pc, frozen_pred, as_joint_scores(e1))
    bs = cfg["bootstrap"]
    kw = {"resamples": bs["resamples"], "seed": bs["seed"]}
    final_metrics, final_pc, final_pred, final_scores = systems["final"]
    out = {"manifest_sha256": sha256_file(MANIFEST), "claims": len(rows), "tier": m["choice"]["tier"],
           "plan": m["choice"]["plan"], "final": final_metrics,
           "final_ci": {mt: group_bootstrap(final_pc, assignment, metric=mt, **kw)
                        for mt in ("abstract_label_only", "abstract_label_rationale", "sentence_selection",
                                   "sentence_selection_label")},
           "comparators": {"e1_frozen": {k: e1_res[k] for k in ("abstract_label_only", "abstract_label_rationale")},
                           "e1_tier2": {k: t2_metrics[k] for k in ("abstract_label_only", "abstract_label_rationale")},
                           "e1_reference_fold": ref_fold},
           "delta_final_minus_e1_frozen": group_bootstrap(final_pc, assignment, other=e1_pc, **kw),
           "delta_final_minus_e1_tier2": group_bootstrap(final_pc, assignment, other=t2_pc, **kw),
           "access_marker": json.loads((V3 / "protocol" / "access" / f"{RESERVE_NAME}.json").read_text())}
    OUT.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    from final_jrv.orchestrate import write_predictions

    write_predictions(RUNS / "reserve_predictions.jsonl", final_pred, final_scores,
                      {"temperature": decision.get("temperature", 1.0)})
    write_json(RUNS / "reserve_gold_snapshot.json", {str(r["id"]): r["evidence"] for r in rows})  # git-ignored
    write_json(RUNS / "reserve_pools.json", {str(k): v for k, v in pools.items()})
    with (OUT / "confusion.csv").open("w", newline="", encoding="utf-8") as handle:
        w = csv.writer(handle)
        w.writerow(["gold\\pred", "NEI", "SUPPORT", "CONTRADICT"])
        for name, row in zip(("NEI", "SUPPORT", "CONTRADICT"), final_metrics["pairs"]["confusion_rows_gold_cols_pred"],
                             strict=True):
            w.writerow([name, *row])
    write_json(OUT / "metrics.json", out)
    f = out["final"]["abstract_label_only"]
    log(f"evaluate: reserve abstract label-only F1 {f['f1']:.4f} (P {f['precision']:.4f}, R {f['recall']:.4f}), "
        f"CI {out['final_ci']['abstract_label_only']['ci95']}")
    return out
