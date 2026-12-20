"""Phase 3 independent recomputation for the comprehensive audit (D-053).

Fresh code: it does NOT import any project evaluation or scoring module (papersentry.evaluation,
papersentry_v3.scifact_metrics / evaluate, final_jrv.evaluate / decide). It reads saved predictions and recomputes:

  A. PubMed 200k RCT: accuracy, macro P/R/F1, per-class F1 and confusion for every model, from pubmed.jsonl.
  B. STANDARD agent: claim accuracy / macro-F1 per condition from scifact.jsonl, trace statistics, and an
     independent claim-level paired bootstrap (own seed) for agent vs single-pass baselines.
  C. FINAL_JRV CV: SciFact abstract- and sentence-level metrics per outer fold from predictions_outer.jsonl
     (and E1 as frozen from its saved predictions) against the recorded metrics.
  D. Reserve: NO labels are read. Internal consistency of the recorded aggregate metrics, the predictions hash
     against the R1 record, the access marker, and the Phase 2 independent verification statuses.
  E. Leakage: fold / group / reserve isolation by IDs only, PubMed PMID overlap across processed splits.
  F. Windowing: with the real SciBERT tokenizer and max length, every gold rationale sentence of every
     training-pool evidence abstract falls in some window.

Gold labels come only through papersentry_v3.access.training_pool(), which always excludes the sealed reserve.
Output: v3/results/FINAL_JRV/phase3/AUDIT_RECOMPUTE.json (exit 0 if every comparison matches).
"""

import hashlib
import json
import random
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "v2" / "src", ROOT / "v3" / "src"):
    sys.path.insert(0, str(p))
RES = ROOT / "v3" / "results" / "FINAL_JRV"
RUNS = ROOT / "v3" / "runs" / "FINAL_JRV"
SEED_DIR = "seed-231000814"
OUT = RES / "phase3" / "AUDIT_RECOMPUTE.json"
TOL = 1e-9
checks: list = []


def rj(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def check(name: str, recorded, mine, tol=TOL) -> bool:
    if isinstance(recorded, (int, float)) and isinstance(mine, (int, float)):
        ok = abs(float(recorded) - float(mine)) <= tol
    else:
        ok = recorded == mine
    checks.append({"check": name, "recorded": recorded, "recomputed": mine, "ok": bool(ok)})
    return ok


def flag(name: str, ok: bool, detail=None):
    checks.append({"check": name, "ok": bool(ok), "detail": detail})


def prf(c, p, g):
    pr = c / p if p else 0.0
    rc = c / g if g else 0.0
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)


# ---------------------------------------------------------------- A. PubMed
def pubmed():
    r = rj(ROOT / "artifacts" / "metrics" / "standard" / "results.json")["pubmed"]["models"]
    rows = [json.loads(x) for x in (ROOT / "artifacts" / "predictions" / "standard" / "pubmed.jsonl")
            .read_text(encoding="utf-8").splitlines() if x.strip()]
    out = {}
    for model, rec in r.items():
        classes = list(rec["per_class"])
        idx = {c: i for i, c in enumerate(classes)}
        conf = [[0] * len(classes) for _ in classes]
        for x in rows:
            conf[idx[x["gold"]]][idx[x["models"][model]["predicted"]]] += 1
        n = sum(map(sum, conf))
        acc = sum(conf[i][i] for i in range(len(classes))) / n
        f1s, ps, rs = [], [], []
        for i, c in enumerate(classes):
            tp = conf[i][i]
            pp = sum(conf[j][i] for j in range(len(classes)))
            gg = sum(conf[i])
            p, rc, f = prf(tp, pp, gg)
            ps.append(p)
            rs.append(rc)
            f1s.append(f)
            check(f"pubmed.{model}.per_class.{c}.f1", rec["per_class"][c]["f1"], f, 1e-9)
        check(f"pubmed.{model}.n", rec["n"], n)
        check(f"pubmed.{model}.accuracy", rec["accuracy"], acc)
        check(f"pubmed.{model}.macro_f1", rec["macro_f1"], sum(f1s) / len(f1s))
        check(f"pubmed.{model}.macro_precision", rec["macro_precision"], sum(ps) / len(ps))
        check(f"pubmed.{model}.macro_recall", rec["macro_recall"], sum(rs) / len(rs))
        check(f"pubmed.{model}.confusion", rec["confusion"], conf)
        out[model] = {"accuracy": acc, "macro_f1": sum(f1s) / len(f1s), "n": n, "classes": classes}
    return out


# ---------------------------------------------------------------- B. STANDARD agent
def claim_macro(gold, pred):
    labels = ["SUPPORT", "CONTRADICT", "NEI"]
    f = []
    for c in labels:
        tp = sum(g == c and p == c for g, p in zip(gold, pred))
        pp = sum(p == c for p in pred)
        gg = sum(g == c for g in gold)
        f.append(prf(tp, pp, gg)[2])
    return sum(f) / 3


def agent():
    res = rj(ROOT / "artifacts" / "metrics" / "standard" / "results.json")["scifact"]["verification"]
    rows = [json.loads(x) for x in (ROOT / "artifacts" / "predictions" / "standard" / "scifact.jsonl")
            .read_text(encoding="utf-8").splitlines() if x.strip()]
    gold = [r["gold_label"] for r in rows]
    out = {}
    for cond in ("single", "single_budget_matched", "agent", "without_reranking", "classical", "oracle"):
        pred = [r["conditions"][cond]["label"] for r in rows]
        m = claim_macro(gold, pred)
        acc = sum(g == p for g, p in zip(gold, pred)) / len(rows)
        check(f"agent.{cond}.claim_macro_f1", res[cond]["claim_macro_f1"], m)
        check(f"agent.{cond}.claim_accuracy", res[cond]["claim_accuracy"], acc)
        out[cond] = {"claim_macro_f1": m, "claim_accuracy": acc}
    a = [r["conditions"]["agent"] for r in rows]
    stops = Counter(x["stop_reason"] for x in a)
    rounds = Counter(sum(1 for s in x["action_trace"] if s.get("action") == "retrieve") or
                     len({s.get("round") for s in x["action_trace"] if "round" in s}) for x in a)
    mean_docs = sum(x["assessed_documents"] for x in a) / len(a)
    check("agent.mean_assessed_documents", res["agent"]["mean_assessed_documents"], round(mean_docs, 2), 1e-9)
    check("agent.bounded.max_assessed_documents<=12", True, max(x["assessed_documents"] for x in a) <= 12)
    abst = sum(1 for x in a if x.get("abstained"))
    out["trace"] = {"stop_reasons": dict(stops), "rounds_histogram_raw": {str(k): v for k, v in rounds.items()},
                    "abstained": abst, "answered": len(a) - abst, "mean_assessed_documents": mean_docs,
                    "max_assessed_documents": max(x["assessed_documents"] for x in a)}
    # independent paired bootstrap over claims (own seed; not the recorded procedure)
    rng = random.Random(20261220)
    n = len(rows)
    preds = {c: [r["conditions"][c]["label"] for r in rows] for c in ("agent", "single", "single_budget_matched")}
    boot = {}
    for other in ("single", "single_budget_matched"):
        ds = []
        for _ in range(2000):
            ix = [rng.randrange(n) for _ in range(n)]
            g = [gold[i] for i in ix]
            ds.append(claim_macro(g, [preds["agent"][i] for i in ix]) - claim_macro(g, [preds[other][i] for i in ix]))
        ds.sort()
        boot[f"agent_minus_{other}"] = {"point": claim_macro(gold, preds["agent"]) - claim_macro(gold, preds[other]),
                                        "ci95": [ds[49], ds[1949]], "draws": 2000, "seed": 20261220,
                                        "unit": "claim (independent check)"}
        rec = rj(ROOT / "artifacts" / "metrics" / "standard" / "results.json")["scifact"]["paired_bootstrap"][
            f"agent_minus_{other}"]
        check(f"agent.paired.agent_minus_{other}.point", rec["point_delta"], boot[f"agent_minus_{other}"]["point"])
        flag(f"agent.paired.agent_minus_{other}.independent_ci_includes_zero",
             boot[f"agent_minus_{other}"]["ci95"][0] <= 0 <= boot[f"agent_minus_{other}"]["ci95"][1],
             {"independent": boot[f"agent_minus_{other}"]["ci95"], "recorded": rec["paired_delta_ci95"]})
    out["independent_bootstrap"] = boot
    return out


# ---------------------------------------------------------------- C. FINAL_JRV CV
def scifact_counts(gold: dict, pred: dict):
    """gold: doc -> {"label", "rationales": [set]}; pred: doc -> {"label", "sentences"}. Official SciFact rules."""
    c = {k: [0, 0, 0] for k in ("abstract_label_only", "abstract_label_rationale", "sentence_selection",
                                "sentence_selection_label")}
    c["abstract_label_only"][2] = c["abstract_label_rationale"][2] = len(gold)
    ns = sum(len(r) for g in gold.values() for r in g["rationales"])
    c["sentence_selection"][2] = c["sentence_selection_label"][2] = ns
    for doc, p in pred.items():
        if p["label"] == "NEI":
            continue
        sents = list(dict.fromkeys(p["sentences"]))
        c["abstract_label_only"][1] += 1
        c["abstract_label_rationale"][1] += 1
        c["sentence_selection"][1] += len(sents)
        c["sentence_selection_label"][1] += len(sents)
        g = gold.get(int(doc))
        if not g:
            continue
        ok = p["label"] == g["label"]
        if ok:
            c["abstract_label_only"][0] += 1
            first = set(sents[:3])
            c["abstract_label_rationale"][0] += any(r <= first for r in g["rationales"])
        chosen = set(sents)
        for s in sents:
            if any(s in r and r <= chosen for r in g["rationales"]):
                c["sentence_selection"][0] += 1
                c["sentence_selection_label"][0] += ok
    return c


def gold_of(row):
    out = {}
    for doc, rats in row["evidence"].items():
        labels = {r["label"] for r in rats}
        assert len(labels) == 1
        out[int(doc)] = {"label": labels.pop(), "rationales": [set(r["sentences"]) for r in rats]}
    return out


def cv():
    from papersentry_v3.access import training_pool

    pool = {r["id"]: r for r in training_pool()}
    folds = rj(ROOT / "v3" / "protocol" / "folds_A.json")
    fold_of = {int(k): v for k, v in folds["fold_of"].items()}
    cvrec = rj(RES / "cv.json")
    out = {"folds": {}}
    f1s, e1s = [], []
    for f in cvrec["folds_completed"]:
        held = [i for i, ff in sorted(fold_of.items()) if ff == f]
        unit = RUNS / cvrec["selected"] / f"fold-{f}" / SEED_DIR
        pred = {c: {} for c in held}
        for line in (unit / "predictions_outer.jsonl").read_text(encoding="utf-8").splitlines():
            x = json.loads(line)
            pred[x["claim_id"]][x["doc_id"]] = x
        tot = {k: [0, 0, 0] for k in ("abstract_label_only", "abstract_label_rationale", "sentence_selection",
                                      "sentence_selection_label")}
        for c in held:
            cc = scifact_counts(gold_of(pool[c]), pred[c])
            for k in tot:
                tot[k] = [a + b for a, b in zip(tot[k], cc[k])]
        rec = rj(unit / "metrics_outer.json")
        for k, (c_, p_, g_) in tot.items():
            pr, rc, f1 = prf(c_, p_, g_)
            check(f"cv.fold{f}.{k}.f1", rec[k]["f1"], f1)
            check(f"cv.fold{f}.{k}.counts", [rec[k]["correct"], rec[k]["predicted"], rec[k]["gold"]], [c_, p_, g_])
        f1s.append(prf(*tot["abstract_label_only"])[2])
        e1 = rj(RUNS / "E1_ref" / f"fold-{f}" / SEED_DIR / "predictions_e1_frozen_outer.json")
        et = [0, 0, 0]
        for c in held:
            cc = scifact_counts(gold_of(pool[c]), {int(d): v for d, v in e1.get(str(c), {}).items()})
            et = [a + b for a, b in zip(et, cc["abstract_label_only"])]
        e1f = prf(*et)[2]
        check(f"cv.fold{f}.E1_frozen.f1", cvrec["per_fold"][str(f)]["e1_frozen_f1"], e1f)
        e1s.append(e1f)
        out["folds"][f] = {"claims": len(held), "final_jrv_f1": f1s[-1], "e1_f1": e1f}
    check("cv.mean_outer_f1.FINAL_JRV", cvrec["mean_outer_f1"]["jrv"], sum(f1s) / len(f1s))
    check("cv.mean_outer_f1.E1", cvrec["mean_outer_f1"]["e1_frozen"], sum(e1s) / len(e1s))
    out["mean_outer_f1"] = {"FINAL_JRV": sum(f1s) / len(f1s), "E1": sum(e1s) / len(e1s)}
    return out, pool, fold_of


# ---------------------------------------------------------------- D. Reserve (no labels)
def reserve():
    m = rj(RES / "reserve" / "metrics.json")
    out = {}
    for sysname, block in (("FINAL_JRV", m["final"]), ("E1_CAL", m["comparators"]["e1_tier2"]),
                           ("E1", m["comparators"]["e1_frozen"])):
        for k in ("abstract_label_only", "abstract_label_rationale"):
            b = block[k]
            p, r, f = prf(b["correct"], b["predicted"], b["gold"])
            check(f"reserve.{sysname}.{k}.f1_from_recorded_counts", b["f1"], f)
            check(f"reserve.{sysname}.{k}.precision_from_recorded_counts", b["precision"], p)
            check(f"reserve.{sysname}.{k}.recall_from_recorded_counts", b["recall"], r)
    conf = [[int(v) for v in line.split(",")[1:]] for line in
            (RES / "reserve" / "confusion.csv").read_text(encoding="utf-8").splitlines()[1:] if line.strip()]
    check("reserve.confusion.csv == metrics.json", m["final"]["pairs"]["confusion_rows_gold_cols_pred"], conf)
    rec = rj(RES / "reserve" / "predictions_record.json")
    check("reserve.predictions_sha256 == R1 record (file hash only, content not parsed)", rec["predictions_sha256"],
          sha(RES / "reserve" / "predictions.jsonl"))
    acc = rj(ROOT / "v3" / "protocol" / "access" / "scifact-internal-reserve.json")
    check("reserve.access_marker.accesses", 1, len(acc.get("accesses", [])))
    iv = rj(RES / "phase2" / "INDEPENDENT_VERIFICATION.json")
    rc = [c for c in iv["checks"] if c["metric"].startswith("reserve.")]
    flag("reserve.phase2_independent_verification_all_match", all(c["status"] == "MATCH" for c in rc),
         {"reserve_checks": len(rc)})
    s = rj(RES / "final" / "summary.json")["headline"]
    check("reserve.summary.f1 == metrics", m["final"]["abstract_label_only"]["f1"], s["reserve_f1"])
    check("reserve.summary.delta_vs_e1_cal == metrics", m["delta_final_minus_e1_tier2"]["point"],
          s["reserve_delta_vs_e1_cal"])
    check("reserve.summary.delta_vs_e1 == metrics", m["delta_final_minus_e1_frozen"]["point"],
          s["reserve_delta_vs_e1"])
    out["claims"] = m["claims"]
    return out


# ---------------------------------------------------------------- E. Leakage (IDs only)
def leakage(pool, fold_of):
    from papersentry_v3.access import RESERVE
    from papersentry_v3.seal import sealed_ids

    reserve_ids = sealed_ids(RESERVE)
    flag("leak.reserve_sealed_ids_present", len(reserve_ids) > 0, {"n": len(reserve_ids)})
    flag("leak.training_pool ∩ reserve = ∅", not (set(pool) & reserve_ids))
    flag("leak.fold claims ∩ reserve = ∅", not (set(fold_of) & reserve_ids))
    flag("leak.fold claims ⊆ training pool", set(fold_of) <= set(pool))
    groups = rj(ROOT / "v3" / "protocol" / "groups.json")["A"]["assignment"]
    g2f: dict = {}
    for c, f in fold_of.items():
        g2f.setdefault(groups[str(c)], set()).add(f)
    flag("leak.every Protocol A group sits in exactly one outer fold", all(len(v) == 1 for v in g2f.values()),
         {"groups": len(g2f)})
    std = [json.loads(x)["claim_id"] for x in (ROOT / "artifacts" / "predictions" / "standard" / "scifact.jsonl")
           .read_text(encoding="utf-8").splitlines() if x.strip()]
    flag("leak.STANDARD evaluation claims ∩ reserve = ∅", not (set(std) & reserve_ids), {"standard_claims": len(std)})
    out = {"reserve_ids": len(reserve_ids), "training_pool": len(pool), "fold_claims": len(fold_of),
           "groups": len(g2f)}
    proc = ROOT / "data" / "processed" / "standard"
    pm = {}
    for split in ("train", "validation", "final"):
        p = proc / f"pubmed_{split}.jsonl"
        if p.exists():
            ids = set()
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    x = json.loads(line)
                    ids.add(str(x.get("pmid") or x.get("abstract_id") or x.get("id")))
            pm[split] = ids
    if len(pm) == 3:
        ov = {f"{a}&{b}": len(pm[a] & pm[b]) for a, b in (("train", "validation"), ("train", "final"),
                                                         ("validation", "final"))}
        flag("leak.PubMed abstract (PMID) overlap across processed splits = 0", all(v == 0 for v in ov.values()), ov)
        out["pubmed_abstracts"] = {k: len(v) for k, v in pm.items()}
    else:
        flag("leak.PubMed processed splits available", False, "processed PubMed files not found")
    return out


# ---------------------------------------------------------------- F. Windowing coverage
def windowing(pool):
    from transformers import AutoTokenizer

    from papersentry_v3.access import shared_corpus

    man = rj(RES / "FREEZE_MANIFEST.json")
    max_len = man["preprocessing"]["max_len"]
    snap = rj(RES / "validate.json")["scibert_path"].replace("\\", "/")
    tok = AutoTokenizer.from_pretrained(str(ROOT / snap), local_files_only=True)
    docs = shared_corpus()
    cache: dict = {}

    def ids(t):
        if t not in cache:
            cache[t] = len(tok(t, add_special_tokens=False)["input_ids"])
        return cache[t]

    lost = covered = abstracts = multi = truncated_first = 0
    for row in pool.values():
        claim_len = min(ids(row["claim"]), 64)
        for doc, rats in row["evidence"].items():
            d = docs[int(doc)]
            head = 1 + claim_len + 1 + min(ids(d["title"]), 48) + 1
            # independent re-implementation of whole-sentence windowing
            start, windows, sents = 0, [], d["abstract"]
            while True:
                used, kept = head, 0
                for i, s in enumerate(sents[start:]):
                    n = ids(s)
                    room = max_len - used - 1
                    if n > room:
                        if i == 0 and room > 0:
                            n, truncated_first = room, truncated_first + 1
                        else:
                            break
                    used += n + 1
                    kept += 1
                windows.append((start, kept))
                start += kept
                if start >= len(sents) or kept == 0:
                    break
            abstracts += 1
            multi += len(windows) > 1
            for r in rats:
                for s in r["sentences"]:
                    if any(o <= s < o + k for o, k in windows):
                        covered += 1
                    else:
                        lost += 1
    flag("windowing.gold rationale sentences lost = 0", lost == 0,
         {"covered": covered, "lost": lost, "evidence_abstracts": abstracts, "needing_multiple_windows": multi,
          "first_sentence_truncated_windows": truncated_first, "max_len": max_len})
    return {"covered": covered, "lost": lost, "evidence_abstracts": abstracts, "multi_window": multi,
            "first_sentence_truncated": truncated_first, "max_len": max_len}


if __name__ == "__main__":
    result = {"created_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z")}
    result["pubmed"] = pubmed()
    result["agent"] = agent()
    result["cv"], pool, fold_of = cv()
    result["reserve"] = reserve()
    result["leakage"] = leakage(pool, fold_of)
    result["windowing"] = windowing(pool)
    result["checks"] = checks
    result["summary"] = {"checks": len(checks), "ok": sum(c["ok"] for c in checks),
                         "failed": [c["check"] for c in checks if not c["ok"]]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1, default=list), encoding="utf-8")
    print(json.dumps(result["summary"], indent=1))
    sys.exit(0 if not result["summary"]["failed"] else 1)
