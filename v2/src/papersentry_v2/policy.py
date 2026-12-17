"""Validation-only policy selection and bounded, evidence-gated claim auditing."""

import itertools
from dataclasses import asdict, dataclass
from statistics import mean
from time import perf_counter
from urllib.parse import quote_plus

from sklearn.metrics import f1_score

from papersentry.agents.workflow import counter_query
from papersentry.data.schema import LABELS, claim_label
from papersentry.models.examples import Example
from papersentry.retrieval.index import BM25, DenseIndex, HybridIndex
from papersentry_v2.context import contained, digest
from papersentry_v2.inputs import evidence_span


@dataclass(frozen=True)
class Policy:
    confidence: float
    margin: float
    relevance: float
    early_sources: int


class Candidates:
    """Score each claim-document pair once, with lazy query expansion and sentence-aware inputs."""

    def __init__(self, query, documents, index, ranker, verifier, budget, guard=lambda: None):
        self.query = query
        self.documents = documents
        self.index = index
        self.ranker = ranker
        self.verifier = verifier
        self.budget = budget
        self.guard = guard
        self.scores: dict[int, dict] = {}
        self.queries: dict[tuple[str, str], list] = {}

    def retrieve(self, query: str, method: str) -> list[dict]:
        key = (query, method)
        if key in self.queries:
            return self.queries[key]
        self.guard()
        hits = self.index.search(query, self.budget["candidate_pool"], method)
        missing = [hit.doc_id for hit in hits if hit.doc_id not in self.scores]
        if missing:
            sentences = [(doc, i, text) for doc in missing
                         for i, text in enumerate(self.documents[doc]["abstract"])]
            scores = self.ranker.probabilities(
                [Example(self.query, 0, str(doc), pair=text) for doc, _, text in sentences],
            )[:, 1]
            ranks = {doc: [] for doc in missing}
            for (doc, i, text), prob in zip(sentences, scores, strict=True):
                ranks[doc].append({"index": i, "text": text, "score": float(prob)})
            selected = {}
            for doc, items in ranks.items():
                strongest = sorted(items, key=lambda item: (-item["score"], item["index"]))[:3]
                selected[doc] = sorted(strongest, key=lambda item: item["index"])
            self.guard()
            pairs = [Example(self.query, 0, str(doc), pair=evidence_span(
                self.documents[doc], [item["index"] for item in selected[doc]],
            )) for doc in missing]
            probs = self.verifier.probabilities(pairs)
            for doc, values in zip(missing, probs, strict=True):
                title = self.documents[doc]["title"]
                self.scores[doc] = {
                    "doc_id": doc, "title": title, "evidence": selected[doc],
                    "relevance": max(item["score"] for item in selected[doc]),
                    "probabilities": dict(zip(LABELS, map(float, values), strict=True)),
                    "source": f"https://www.semanticscholar.org/search?q={quote_plus(title)}",
                }
        ranked = sorted(hits, key=lambda hit: -self.scores[hit.doc_id]["relevance"])
        result = [self.scores[hit.doc_id] | {"retrieval_score": hit.score} for hit in ranked]
        self.queries[key] = result
        return result


def gate(doc: dict, policy: Policy) -> dict:
    ranked = sorted(doc["probabilities"], key=lambda key: -doc["probabilities"][key])
    raw_label = ranked[0]
    confidence = doc["probabilities"][raw_label]
    margin = confidence - doc["probabilities"][ranked[1]]
    accepted = (raw_label != "NEI" and confidence >= policy.confidence and margin >= policy.margin
                and doc["relevance"] >= policy.relevance)
    return doc | {"raw_label": raw_label, "raw_confidence": confidence, "margin": margin,
                  "label": raw_label if accepted else "NEI", "confidence": confidence if accepted else
                  doc["probabilities"]["NEI"], "accepted_direction": accepted}


def _state(documents: list[dict]) -> tuple[str, float | None, dict]:
    groups = {label: [row["doc_id"] for row in documents if row["label"] == label] for label in LABELS[1:]}
    directions = [label for label in groups if groups[label]]
    if len(directions) == 1:
        label = directions[0]
        return label, max(row["confidence"] for row in documents if row["label"] == label), groups
    return "NEI", None, groups


def audit(provider, policy: Policy, budget: dict, agentic: bool = True) -> dict:
    """Stop on a conflict, bounded exhaustion, or post-challenge agreement."""
    started = perf_counter()
    query = provider.query
    label, confidence, groups = _state([])
    checked, seen, trace = [], set(), []
    followup, reason, method = query, "original claim", "hybrid"
    rounds = budget["rounds"] if agentic else 1
    stop = "round_limit" if agentic else "single_pass"
    for round_no in range(1, rounds + 1):
        candidates = provider.retrieve(followup, method)
        remaining = min(budget["initial_docs"], budget["max_docs"] - len(seen))
        batch = [row for row in candidates if row["doc_id"] not in seen][:remaining]
        judged = [gate(row, policy) for row in batch]
        checked.extend(judged)
        seen.update(row["doc_id"] for row in judged)
        label, confidence, groups = _state(checked)
        trace.append({"round": round_no, "query": followup, "method": method, "reason": reason,
                      "reranked_candidates": [row["doc_id"] for row in candidates],
                      "assessed": [{"doc_id": row["doc_id"], "raw_label": row["raw_label"],
                                    "accepted_direction": row["accepted_direction"], "margin": row["margin"],
                                    "relevance": row["relevance"],
                                    "sentence_indices": [item["index"] for item in row["evidence"]]} for row in judged]})
        if all(groups.values()):
            stop = "opposing_model_signals"
            break
        if len(seen) >= budget["max_docs"]:
            stop = "document_budget"
            break
        if not agentic:
            break
        if round_no > 1 and label in groups and len(groups[label]) >= policy.early_sources:
            stop = "agreement_after_follow_up"
            break
        if not batch and round_no == rounds:
            stop = "candidates_exhausted"
            break
        followup, reason = counter_query(query, label, round_no)
        method = "bm25" if round_no > 1 and followup == query else "hybrid"
    return {"claim": query, "label": label, "confidence": confidence, "threshold": policy.confidence,
            "abstained": label == "NEI", "conflicting_model_signals": all(groups.values()),
            "directional_sources": groups, "documents": checked, "assessed_documents": len(seen),
            "latency_seconds": perf_counter() - started, "action_trace": trace, "stop_reason": stop}


def select_policy(rows: list[dict], providers: list, budget: dict, guard=lambda: None) -> tuple[Policy, dict]:
    """Optimize internal validation macro-F1 with prespecified polarity and work tie breaks."""
    grid = [Policy(*values) for values in itertools.product(
        (0.40, 0.50, 0.60, 0.70), (0.0, 0.10, 0.20), (0.0, 0.35, 0.50), (2, 3),
    )]
    truth, results = [], [[] for _ in grid]
    for row, provider in zip(rows, providers, strict=True):
        gold = claim_label(row)
        if gold == "MIXED":
            continue
        guard()
        truth.append(gold)
        for policy, values in zip(grid, results, strict=True):
            result = audit(provider, policy, budget)
            values.append((result["label"], result["assessed_documents"]))
        # A provider belongs to one validation claim and can release sentence text after scoring.
        provider.queries.clear()
        provider.scores.clear()
    if not truth:
        raise ValueError("No eligible internal validation claims.")
    records = []
    for policy, values in zip(grid, results, strict=True):
        decisions, n_docs = zip(*values, strict=True)
        wrong = sum({y, p} == {"SUPPORT", "CONTRADICT"} for y, p in zip(truth, decisions, strict=True))
        score = f1_score(truth, decisions, labels=LABELS, average="macro", zero_division=0)
        records.append((policy, {"macro_f1": float(score), "direct_polarity_errors": wrong,
                                 "coverage": mean(p != "NEI" for p in decisions), "mean_documents": mean(n_docs)}))
    winner, metrics = max(records, key=lambda item: (item[1]["macro_f1"], -item[1]["direct_polarity_errors"],
                                                     -item[1]["mean_documents"], item[0].confidence,
                                                     item[0].margin, item[0].relevance, item[0].early_sources))
    return winner, {"selection_only": True, "n_claims": len(truth), "grid_size": len(grid),
                    "selected_validation_metrics": metrics, "selected_policy": asdict(winner)}


def build_index(folder, manifest, documents, device, guard=lambda: None):
    assets = manifest["assets"]["dense"]
    texts = {doc: " ".join([row["title"], *row["abstract"]]) for doc, row in documents.items()}
    signature = digest({"file": manifest["files"]["corpus"]["sha256"], "dense": assets,
                        "pooling": "masked_mean_l2_at_256"})
    guard()
    dense = DenseIndex(texts, assets["path"], device, contained(folder, "index"), signature,
                      manifest["config"]["batch"] * 2)
    guard()
    return HybridIndex(BM25(texts), dense)
