"""Independent recomputation of headline metrics from STANDARD prediction files (read-only)."""
import collections
import json
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[3]
P = ROOT / "artifacts/predictions/standard"
R = json.loads((ROOT / "artifacts/metrics/standard/results.json").read_text())

rows = [json.loads(line) for line in open(P / "pubmed.jsonl", encoding="utf-8")]
print("pubmed sentences", len(rows), "abstracts", len({r["pmid"] for r in rows}))
gold = [r["gold"] for r in rows]
for m in rows[0]["models"]:
    pred = [r["models"][m]["predicted"] for r in rows]
    f = f1_score(gold, pred, average="macro")
    print(f"  {m:16s} recomputed mF1={f:.4f} acc={accuracy_score(gold, pred):.4f} reported={R['pubmed']['models'][m]['macro_f1']:.4f}")

sci = [json.loads(line) for line in open(P / "scifact.jsonl", encoding="utf-8")]
print("scifact claims", len(sci), "gold", collections.Counter(r["gold_label"] for r in sci))
conds = list(sci[0]["conditions"])
for c in conds:
    g = [r["gold_label"] for r in sci]
    p = [r["conditions"][c]["label"] for r in sci]
    f = f1_score(g, p, average="macro", labels=["NEI", "SUPPORT", "CONTRADICT"])
    fd = f1_score(g, p, average="macro", labels=["SUPPORT", "CONTRADICT"])
    print(f"  {c:22s} recomputed mF1={f:.4f} dirF1={fd:.4f} reported={R['scifact']['verification'][c]['claim_macro_f1']:.4f}"
          f" predNEI={sum(x == 'NEI' for x in p)}")

agent = [r["conditions"]["agent"] for r in sci]
single = [r["conditions"]["single"] for r in sci]
matched = [r["conditions"]["single_budget_matched"] for r in sci]
print("agent stop reasons", collections.Counter(a["stop_reason"] for a in agent))
print("agent candidate docs", collections.Counter(a["candidate_documents"] for a in agent))
print("agent assessed docs", collections.Counter(a["assessed_documents"] for a in agent))
print("agent conflicting", sum(a["conflicting_model_signals"] for a in agent))
diff = [(r["claim_id"], r["gold_label"], s["label"], a["label"]) for r, s, a in zip(sci, single, agent) if s["label"] != a["label"]]
print("agent!=single on", len(diff), "claims; agent correct", sum(a == g for _, g, s, a in diff),
      "single correct", sum(s == g for _, g, s, a in diff))
diffm = [(r["gold_label"], m["label"], a["label"]) for r, m, a in zip(sci, matched, agent) if m["label"] != a["label"]]
print("agent!=matched on", len(diffm), "agent correct", sum(a == g for g, m, a in diffm), "matched correct", sum(m == g for g, m, a in diffm))
acts = collections.Counter()
for a in agent:
    for step in a["action_trace"]:
        acts[step.get("action") if isinstance(step, dict) else str(step)[:30]] += 1
print("agent action counts", acts.most_common(15))

# retrieval check: recall@10 hybrid recomputed
def rec(mode, k):
    vals = []
    for r in sci:
        gd = set(map(str, r["gold_evidence"]))
        if not gd:
            continue
        ids = list(map(str, r["retrieval"][mode]["ids"][:k]))
        vals.append(len(gd & set(ids)) / len(gd))
    return sum(vals) / len(vals), len(vals)
for mode in ("bm25", "dense", "hybrid", "hybrid_reranked"):
    print("retrieval", mode, "R@10 recomputed %.4f (n=%d)" % rec(mode, 10), "reported %.4f" % R["scifact"]["retrieval"][mode]["at_k"]["10"]["recall"])

# confidence distribution for directional single predictions
conf = [s["confidence"] for s in single if s["confidence"] is not None]
print("single directional confidences: n", len(conf), "min %.3f max %.3f" % (min(conf), max(conf)))
