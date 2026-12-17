"""CPU-only audit of V2 SciFact supervision and hard-negative mining. Writes nothing to the project."""
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "v2" / "src"), str(ROOT / "src")]

from papersentry_v2.inputs import HardMiner, scifact_supervision  # noqa: E402

from papersentry.data.prepare import component_ids, similar_claim  # noqa: E402
from papersentry.data.schema import corpus, linked_documents  # noqa: E402
from papersentry.utils.paths import json_lines  # noqa: E402

base = ROOT / "data/processed/standard"
docs = corpus(ROOT / "data/raw/scifact/corpus.jsonl")
train = json_lines(base / "scifact_train.jsonl")
val = json_lines(base / "scifact_validation.jsonl")
final = json_lines(base / "scifact_final.jsonl")
final_docs = set().union(*(linked_documents(r) for r in final))
val_docs = set().union(*(linked_documents(r) for r in val))
train_docs = set().union(*(linked_documents(r) for r in train))
print("train claims", len(train), "val claims", len(val), "train docs", len(train_docs),
      "train∩val docs", len(train_docs & val_docs), "train∩final docs", len(train_docs & final_docs))

miner = HardMiner(train, docs)
doc_owner = defaultdict(set)
evid_owner = defaultdict(set)
for r in train:
    for d in linked_documents(r):
        doc_owner[d].add(r["id"])
    for d in r["evidence"]:
        evid_owner[int(d)].add(r["id"])
claims = {r["id"]: r for r in train}
comp_nodoc = component_ids(train, group_documents=False)

mined, outside, in_final, evid_other, evid_similar, linked_similar = 0, 0, 0, 0, 0, 0
examples = []
for r in train:
    own = linked_documents(r)
    hits, _ = miner.candidates(r["claim"], own)
    for d in hits:
        mined += 1
        outside += d not in train_docs
        in_final += d in final_docs
        owners = doc_owner[d] - {r["id"]}
        if evid_owner[d] - {r["id"]}:
            evid_other += 1
        sim = [o for o in owners if similar_claim(r["claim"], claims[o]["claim"]) or comp_nodoc[o] == comp_nodoc[r["id"]]]
        if sim:
            linked_similar += 1
            if evid_owner[d] & set(sim):
                evid_similar += 1
                if len(examples) < 5:
                    o = next(iter(evid_owner[d] & set(sim)))
                    examples.append((r["id"], r["claim"], o, claims[o]["claim"], d))
print("mined docs", mined, "| outside training-linked pool", outside, "| also linked to a final claim", in_final)
print("mined doc is gold evidence for another training claim:", evid_other)
print("mined doc linked to a near-duplicate/variant training claim:", linked_similar,
      "| of which it is that variant's gold evidence:", evid_similar)
for e in examples:
    print("  EXAMPLE", e)

tr = scifact_supervision(train, docs, 231000814, training=True)
va = scifact_supervision(val, docs, 231000814 + 1, training=False)
for name, s in (("train", tr), ("val", va)):
    for job in ("verifier", "ranker"):
        print(name, job, len(s[job]), "labels", dict(Counter(x.label for x in s[job])),
              "sources", dict(Counter(x.source for x in s[job])))
print("mining counts", tr["mining"])
