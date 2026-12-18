"""Claim grouping for Protocols A and B, with an automatic connected-component audit.

Rules (EVALUATION_PROTOCOL.md §2):
  lexical   STANDARD ``similar_claim`` near-duplicates (reused unchanged)
  negation  the same rule after removing negation/polarity cues and numbers
  embedding frozen MiniLM cosine >= threshold (threshold fixed from the manual grouping audit)
  documents shared cited or evidence document (Protocol B only)
"""

import re
from collections import Counter, defaultdict

import numpy as np

from papersentry.data.prepare import similar_claim
from papersentry.data.schema import linked_documents

NEGATION_CUES = {
    "not", "no", "never", "none", "neither", "nor", "without", "cannot", "can't", "doesn't", "don't", "didn't",
    "isn't", "aren't", "wasn't", "weren't", "won't", "fails", "fail", "failed", "lack", "lacks", "absent",
    "does", "do", "did",  # do-support accompanies most negations ("X does not reduce Y")
}
POLARITY = {
    "increase": "change", "increases": "change", "increased": "change", "increasing": "change",
    "decrease": "change", "decreases": "change", "decreased": "change", "decreasing": "change",
    "reduce": "change", "reduces": "change", "reduced": "change", "reducing": "change",
    "higher": "level", "lower": "level", "more": "amount", "less": "amount", "fewer": "amount",
    "positive": "sign", "negative": "sign", "positively": "sign", "negatively": "sign",
    "promotes": "affects", "inhibits": "affects", "promote": "affects", "inhibit": "affects",
    "enhances": "affects", "suppresses": "affects", "upregulates": "regulates", "downregulates": "regulates",
    "beneficial": "effect", "harmful": "effect", "safe": "safety", "unsafe": "safety",
    "effective": "efficacy", "ineffective": "efficacy", "likely": "likelihood", "unlikely": "likelihood",
}
TOKEN = re.compile(r"[a-z0-9']+")


def negation_normalised(text: str) -> str:
    tokens = [POLARITY.get(t, t) for t in TOKEN.findall(text.casefold())
              if t not in NEGATION_CUES and not re.fullmatch(r"[0-9.]+", t)]
    return " ".join(tokens)


class UnionFind:
    def __init__(self, items):
        self.parent = {item: item for item in items}

    def root(self, item):
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def merge(self, left, right) -> bool:
        a, b = sorted((self.root(left), self.root(right)))
        if a == b:
            return False
        self.parent[b] = a
        return True

    def groups(self) -> dict:
        return {item: self.root(item) for item in self.parent}


def claim_edges(rows: list[dict], similarity: np.ndarray | None, threshold: float | None) -> dict[str, list]:
    """Candidate edges per rule (claim ID pairs). Embedding edges need a precomputed cosine matrix."""
    edges = {"lexical": [], "negation": [], "embedding": [], "documents": []}
    normal = [negation_normalised(row["claim"]) for row in rows]
    owners = defaultdict(list)
    for i, row in enumerate(rows):
        for doc in linked_documents(row):
            owners[doc].append(row["id"])
        for j in range(i):
            pair = (rows[j]["id"], row["id"])
            if similar_claim(row["claim"], rows[j]["claim"]):
                edges["lexical"].append(pair)
            elif similar_claim(normal[i], normal[j]):
                edges["negation"].append(pair)
            if similarity is not None and threshold is not None and similarity[i, j] >= threshold:
                edges["embedding"].append(pair)
    for ids in owners.values():
        edges["documents"] += [(ids[0], other) for other in ids[1:]]
    return edges


def build_groups(rows: list[dict], edges: dict[str, list], rules: tuple[str, ...]) -> dict:
    finder = UnionFind([row["id"] for row in rows])
    merges = Counter()
    for rule in rules:
        for left, right in edges[rule]:
            merges[rule] += finder.merge(left, right)
    return {"assignment": finder.groups(), "effective_merges": dict(merges)}


def component_audit(rows: list[dict], assignment: dict, edges: dict[str, list], rules: tuple[str, ...],
                    labels: dict, giant_fraction: float) -> dict:
    """Numbers-only audit of connected components; flags components too large to balance folds."""
    members = defaultdict(list)
    for row in rows:
        members[assignment[row["id"]]].append(row["id"])
    sizes = sorted((len(v) for v in members.values()), reverse=True)
    by_root = {}
    for rule in rules:
        for left, _ in edges[rule]:
            by_root.setdefault(assignment[left], Counter())[rule] += 1
    docs = {row["id"]: linked_documents(row) for row in rows}
    largest = sorted(members.items(), key=lambda item: (-len(item[1]), item[0]))[:10]
    n = len(rows)
    return {
        "claims": n, "components": len(members), "singletons": sum(size == 1 for size in sizes),
        "size_histogram": dict(sorted(Counter(sizes).items())),
        "largest_fraction": round(sizes[0] / n, 4),
        "giant_components": [size for size in sizes if size > giant_fraction * n],
        "largest": [{"root_claim_id": root, "size": len(ids),
                     "documents": len(set().union(*(docs[i] for i in ids))),
                     "mixed_labels": len({labels[i] for i in ids}) > 1,
                     "edges_by_rule": dict(by_root.get(root, {}))} for root, ids in largest],
        "mixed_label_components": sum(len({labels[i] for i in ids}) > 1 for ids in members.values()),
    }


def embedding_bins(rows: list[dict], similarity: np.ndarray, edges_lexical: set, bins: list[tuple[float, float]],
                   per_bin: int, seed: int) -> list[dict]:
    """Sample claim pairs per cosine bin for the manual threshold audit (IDs and cosines only)."""
    rng = np.random.default_rng(seed)
    out = []
    ids = [row["id"] for row in rows]
    lower = np.tril_indices(len(rows), -1)
    values = similarity[lower]
    for low, high in bins:
        chosen = np.flatnonzero((values >= low) & (values < high))
        chosen = [c for c in chosen if (ids[lower[1][c]], ids[lower[0][c]]) not in edges_lexical]
        for c in rng.permutation(chosen)[:per_bin]:
            out.append({"left": ids[lower[1][c]], "right": ids[lower[0][c]], "cosine": round(float(values[c]), 4),
                        "bin": [low, high]})
    return out
