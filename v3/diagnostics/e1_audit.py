"""Read-only E1 results audit (v3/docs/E1_RESULTS_AUDIT.md).

Inference only: loads the saved best weights, never trains, never writes into v3/runs/E1 or protocol/.
Detailed per-unit output (claim IDs, doc IDs, labels; no text) -> v3/runs/E1_audit/ (git-ignored).
Aggregate statistics only -> v3/docs/E1_results_audit_stats.json.

Usage (repository root):  .venv\\Scripts\\python.exe -B v3\\diagnostics\\e1_audit.py [--units N]
"""

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "v3" / "src"), str(ROOT / "v2" / "src"), str(ROOT / "src")]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from papersentry_v2.inputs import evidence_span  # noqa: E402
from papersentry_v3 import data, evaluate, experiments, retrieval, scifact_metrics, trainer  # noqa: E402
from papersentry_v3.access import RESERVE, shared_corpus  # noqa: E402
from papersentry_v3.paths import config, digest  # noqa: E402
from papersentry_v3.seal import sealed_ids  # noqa: E402

from papersentry.data.schema import LABELS, linked_documents  # noqa: E402
from papersentry.models.examples import Example  # noqa: E402
from papersentry.utils.paths import read_json, sha256  # noqa: E402

RUNS = ROOT / "v3" / "runs" / "E1"
OUT = ROOT / "v3" / "runs" / "E1_audit"
STATS = ROOT / "v3" / "docs" / "E1_results_audit_stats.json"
NEI = "NEI"
KS = (1, 3, 5, 10, 20)
THRESHOLDS = (0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


# ---------------------------------------------------------------- independent scorer (written from the paper)
def reference_score(gold: dict, predicted: dict) -> dict:
    """SciFact (Wadden et al., 2020) abstract- and sentence-level scoring, written independently of
    scifact_metrics. gold: {claim: {doc: [{"sentences": [...], "label": L}]}}; predicted: {claim: {doc:
    {"label": L, "sentences": [...]}}}; NEI predictions are not predictions."""
    c = Counter()
    gold_abs = sum(len(d) for d in gold.values())
    gold_sent = sum(len(s["sentences"]) for d in gold.values() for sets in d.values() for s in sets)
    for claim, docs in predicted.items():
        for doc, p in docs.items():
            if p["label"] == NEI:
                continue
            sents = list(dict.fromkeys(p["sentences"]))
            c["pred_abs"] += 1
            c["pred_sent"] += len(sents)
            sets = gold.get(claim, {}).get(doc)
            if not sets:
                continue
            labels = {s["label"] for s in sets}
            assert len(labels) == 1, "an abstract carries one label in SciFact"
            label_ok = p["label"] in labels
            if label_ok:
                c["label"] += 1
                if any(set(s["sentences"]) <= set(sents[:3]) for s in sets):
                    c["rationale"] += 1
            for x in sents:
                if any(x in s["sentences"] and set(s["sentences"]) <= set(sents) for s in sets):
                    c["sel"] += 1
                    c["sel_label"] += label_ok

    def prf(k, p, g):
        pr, rc = (k / p if p else 0.0), (k / g if g else 0.0)
        return [k, p, g, 2 * pr * rc / (pr + rc) if pr + rc else 0.0]

    return {"abstract_label_only": prf(c["label"], c["pred_abs"], gold_abs),
            "abstract_label_rationale": prf(c["rationale"], c["pred_abs"], gold_abs),
            "sentence_selection": prf(c["sel"], c["pred_sent"], gold_sent),
            "sentence_selection_label": prf(c["sel_label"], c["pred_sent"], gold_sent)}


def prf(correct, predicted, gold):
    p, r = (correct / predicted if predicted else 0.0), (correct / gold if gold else 0.0)
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "correct": correct, "predicted": predicted, "gold": gold}


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


# ---------------------------------------------------------------- per-unit audit
def audit_unit(fold, seed, fold_data, documents, retriever, device, sets_identity):
    folder = RUNS / f"fold-{fold}" / f"seed-{seed}"
    evaluation, unit = read_json(folder / "evaluation.json"), read_json(folder / "unit.json")
    cfg = experiments.resolve("E1")
    integrity = {"config_digest_matches": evaluation["config_digest"] == cfg["digest"] == unit["config_digest"],
                 "fold_identity_matches": evaluation["fold_identity"] == digest(fold_data.identity)
                 == unit["fold_identity"], "smoke": evaluation["smoke"]}
    models = {}
    for job in ("verifier", "ranker"):
        report = read_json(folder / job / "report.json")
        integrity[f"{job}_weights_sha_ok"] = sha256(folder / job / "best_weights.pt") == report["best_weights"]["sha256"]
        integrity[f"{job}_checkpoints_removed"] = not (folder / job / "checkpoints").exists()
        expected = trainer.component_signature(job, cfg["components"][job], seed, report["precision"],
                                               sets_identity[job])
        integrity[f"{job}_signature_recomputed_ok"] = expected == report["signature"] == \
            evaluation["component_signatures"][job]
        models[job] = trainer.load(job, folder / job, device)
    verifier, ranker = models["verifier"], models["ranker"]
    temperature = evaluation["verifier"]["temperature"]
    settings = cfg["pipeline"]
    held = fold_data.held
    claims = {r["id"]: r["claim"] for r in held}
    gold = {r["id"]: {int(d): rs for d, rs in r["evidence"].items()} for r in held}
    pools = {r["id"]: [h.doc_id for h in retriever.search(r["claim"], settings["rerank_pool"])] for r in held}

    # ---- reproduce the stored pipeline exactly (same code path as evaluate.pipeline) and capture predictions
    keys = sorted({(c, d) for c in claims for d in pools[c]} | {(r["id"], d) for r in held for d in linked_documents(r)})
    rows = [Example(claims[c], 0, str(c), pair=s) for c, d in keys for s in documents[d]["abstract"]]
    probs = ranker.probabilities(rows)[:, 1]
    scores, cursor = {}, 0
    for c, d in keys:
        n = len(documents[d]["abstract"])
        scores[(c, d)] = probs[cursor:cursor + n]
        cursor += n
    chosen = {k: evaluate._rationale(scores[k], settings["rationale_k"], settings["rationale_threshold"]) for k in keys}
    logits = verifier.logits([Example(claims[c], 0, str(c), pair=evidence_span(documents[d], chosen[(c, d)]))
                              for c, d in keys])
    raw = {k: LABELS[int(np.argmax(z))] for k, z in zip(keys, logits, strict=True)}
    calibrated = {k: p for k, p in zip(keys, softmax(np.asarray(logits) / temperature), strict=True)}
    conditions = {
        "hybrid": {c: pools[c][:settings["documents"]] for c in claims},
        "hybrid_reranked": {c: sorted(pools[c], key=lambda d: (-float(scores[(c, d)].max()), pools[c].index(d)))
                            [:settings["documents"]] for c in claims},
        "oracle_documents": {c: sorted(linked_documents(r)) for c, r in ((r["id"], r) for r in held)},
    }
    out = {"fold": fold, "seed": seed, "integrity": integrity, "reproduction": {}, "scorer_agreement": {}}
    predictions = {}
    for name, selected in conditions.items():
        pred = {c: {d: {"label": raw[(c, d)], "sentences": chosen[(c, d)]} for d in docs} for c, docs in selected.items()}
        predictions[name] = pred
        ours = scifact_metrics.evaluate(gold, pred)
        ref = reference_score(gold, pred)
        out["scorer_agreement"][name] = all(
            [ours[m]["correct"], ours[m]["predicted"], ours[m]["gold"]] == ref[m][:3] for m in evaluate.METRICS)
        stored = evaluation["pipeline"][name]
        out["reproduction"][name] = {m: {"stored": [stored[m]["correct"], stored[m]["predicted"], stored[m]["gold"]],
                                         "recomputed": ref[m][:3]} for m in evaluate.METRICS}
        out["reproduction"][name]["documents_identical"] = all(
            stored["documents"][str(c)] == list(docs) for c, docs in selected.items())

    # ---- oracle evidence: gold abstracts with gold rationale sentences
    gold_keys = [(c, d) for c in gold for d in gold[c]]
    if gold_keys:
        oz = verifier.logits([Example(claims[c], 0, str(c), pair=evidence_span(
            documents[d], sorted({s for rs in gold[c][d] for s in rs["sentences"]}))) for c, d in gold_keys])
        oracle_pred = {c: {} for c in claims}
        for (c, d), z in zip(gold_keys, oz, strict=True):
            oracle_pred[c][d] = {"label": LABELS[int(np.argmax(z))],
                                 "sentences": sorted({s for rs in gold[c][d] for s in rs["sentences"]})}
        out["oracle_evidence"] = reference_score(gold, oracle_pred)["abstract_label_only"]
        # gold docs with the ranker's own rationale (oracle document restricted to evidence abstracts)
        out["oracle_evidence_docs_ranker_rationale"] = reference_score(
            gold, {c: {d: {"label": raw[(c, d)], "sentences": chosen[(c, d)]} for d in gold[c]} for c in claims}
        )["abstract_label_only"]

    # ---- retrieval recall@k (gold evidence abstracts; claims with evidence)
    with_ev = [c for c in claims if gold[c]]
    out["retrieval"] = {f"doc_recall@{k}": [sum(len(set(gold[c]) & set(pools[c][:k])) for c in with_ev),
                                            sum(len(gold[c]) for c in with_ev)] for k in KS}
    out["retrieval"] |= {f"claim_hit@{k}": [sum(bool(set(gold[c]) & set(pools[c][:k])) for c in with_ev), len(with_ev)]
                         for k in KS}

    # ---- error taxonomy, per-class and NEI behaviour on the primary condition
    hyb = predictions["hybrid"]
    fp, fn, conf = Counter(), Counter(), Counter()
    for c, docs in hyb.items():
        cited = set(linked_documents(next(r for r in held if r["id"] == c)))
        for d, p in docs.items():
            g = gold[c].get(d)
            glabel = g[0]["label"] if g else None
            conf[(glabel or "no_evidence", p["label"])] += 1
            if p["label"] == NEI:
                continue
            if not gold[c]:
                fp["claim_without_evidence"] += 1
            elif not g:
                fp["cited_non_evidence_doc" if d in cited else "uncited_retrieved_doc"] += 1
            elif p["label"] != glabel:
                fp["evidence_doc_wrong_label"] += 1
        for d, g in gold[c].items():
            if d not in docs:
                fn["not_retrieved_top3"] += 1
            elif docs[d]["label"] == NEI:
                fn["retrieved_but_predicted_NEI"] += 1
            elif docs[d]["label"] != g[0]["label"]:
                fn["retrieved_wrong_label"] += 1
    out["false_positives"], out["false_negatives"] = dict(fp), dict(fn)
    out["confusion_gold_by_pred"] = {f"{g}|{p}": v for (g, p), v in sorted(conf.items())}
    per_class = {}
    for lab in ("SUPPORT", "CONTRADICT"):
        tp = conf[(lab, lab)]
        predicted = sum(v for (g, p), v in conf.items() if p == lab)
        gold_n = sum(len([1 for d, g in gold[c].items() if g[0]["label"] == lab]) for c in claims)
        per_class[lab] = [tp, predicted, gold_n]
    out["per_class_abstract"] = per_class

    # ---- abstention curve (descriptive only; any threshold must be chosen on inner data, never here)
    curve = []
    for t in THRESHOLDS:
        pred = {c: {d: {"label": raw[(c, d)] if raw[(c, d)] != NEI and calibrated[(c, d)].max() >= t else NEI,
                        "sentences": chosen[(c, d)]} for d in docs} for c, docs in conditions["hybrid"].items()}
        curve.append([t, *reference_score(gold, pred)["abstract_label_only"][:3]])
    out["abstention_curve_hybrid"] = curve
    nonev = [(c, d) for c, docs in conditions["hybrid"].items() for d in docs if d not in gold[c]]
    out["nei_rate"] = {"retrieved_non_evidence_docs": [sum(raw[k] == NEI for k in nonev), len(nonev)],
                       "gold_evidence_docs_oracle": [sum(raw[(c, d)] == NEI for c, d in gold_keys), len(gold_keys)],
                       "mean_calibrated_max_prob_on_non_evidence": float(np.mean([calibrated[k].max() for k in nonev]))
                       if nonev else None}
    out["held_claims"], out["held_claims_with_evidence"] = len(claims), len(with_ev)
    del models, verifier, ranker
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def leakage(fold_data_by_fold):
    reserve = sealed_ids(RESERVE)
    out = {}
    for f, fd in fold_data_by_fold.items():
        held, fit, inner = ({r["id"] for r in s} for s in (fd.held, fd.fit, fd.inner))
        a = fd.assignment
        out[f] = {"claim_overlap": len(held & fit) + len(held & inner) + len(fit & inner),
                  "group_overlap_held_vs_train": len({a[i] for i in held} & {a[i] for i in fit | inner}),
                  "group_overlap_fit_vs_inner": len({a[i] for i in fit} & {a[i] for i in inner}),
                  "reserve_ids_present": len((held | fit | inner) & reserve), "pool": len(held | fit | inner)}
    held_all = [i for fd in fold_data_by_fold.values() for i in (r["id"] for r in fd.held)]
    out["each_pool_claim_held_out_once"] = len(held_all) == len(set(held_all))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", type=int, default=None, help="limit units (debug)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and torch.cuda.device_count() else "cpu")
    documents = shared_corpus()
    retriever = retrieval.hybrid(device.type)
    cfg = experiments.resolve("E1")
    folds = {f: data.fold_data(f) for f in range(config()["folds"])}
    identities = {}
    for f, fd in folds.items():
        v = data.verifier_sets(fd, cfg["components"]["verifier"])
        r = data.ranker_sets(fd, cfg["components"]["ranker"])
        identities[f] = {job: digest({"fold": fd.identity, "examples": data.example_identity(
            s["train"] + s["validation"] + s["train_probe"])}) for job, s in (("verifier", v), ("ranker", r))}
        # training supervision must come from fit claims only, validation from inner only
        fit_ids, inner_ids = {x["id"] for x in fd.fit}, {x["id"] for x in fd.inner}
        identities[f]["train_units_fit_only"] = all(int(e.unit) in fit_ids for e in v["train"] + r["train"])
        identities[f]["validation_units_inner_only"] = all(int(e.unit) in inner_ids for e in v["validation"] + r["validation"])
    units = [(f, s) for s in config()["seeds"]["initial"] for f in folds][: args.units]
    results = []
    for f, s in units:
        existing = OUT / f"unit_fold{f}_seed{s}.json"
        if existing.exists():  # resume: completed units are never recomputed or overwritten
            results.append(json.loads(existing.read_text(encoding="utf-8")))
            print(f"fold {f} seed {s}: already audited; kept", flush=True)
            continue
        started = time.perf_counter()
        res = audit_unit(f, s, folds[f], documents, retriever, device, identities[f])
        res["audit_seconds"] = round(time.perf_counter() - started, 1)
        (OUT / f"unit_fold{f}_seed{s}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        results.append(res)
        print(f"fold {f} seed {s}: {res['audit_seconds']} s; integrity {all(v is True or v is False and k == 'smoke' for k, v in res['integrity'].items())}", flush=True)
    sealed = ROOT / "v3" / "protocol" / "sealed.json"
    summary = {"units": len(results), "leakage": leakage(folds),
               "data_construction": {f: {k: v for k, v in d.items() if k not in ("verifier", "ranker")}
                                     for f, d in identities.items()},
               "sealed_json_sha256": hashlib.sha256(sealed.read_bytes()).hexdigest()}
    (OUT / "audit_index.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
