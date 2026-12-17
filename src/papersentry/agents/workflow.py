"""Bounded, local claim auditing with traceable evidence and explicit abstention."""

from dataclasses import asdict, dataclass
from time import perf_counter
from urllib.parse import quote_plus

from papersentry.data.schema import aggregate_label, words


@dataclass(frozen=True)
class Budget:
    initial_docs: int = 5
    max_docs: int = 12
    candidate_pool: int = 12
    max_rounds: int = 3

    def __post_init__(self):
        if (not 0 < self.initial_docs <= self.max_docs or self.candidate_pool < self.initial_docs
                or not 1 <= self.max_rounds <= 6):
            raise ValueError("Invalid agent budget")


STOP = frozenset("the a an in of with is has have and for to are on by be was were this that".split())


def counter_query(text: str, label: str, round_no: int) -> tuple[str, str]:
    terms = [term for term in dict.fromkeys(words(text)) if term not in STOP]
    compact = " ".join(terms[:24]) or text
    if label == "SUPPORT":
        return f"{compact} no effect null results contrary findings", "seek contradictory or null findings"
    if label == "CONTRADICT":
        return f"{compact} association positive effect replication", "seek supporting or replication evidence"
    if round_no % 2:
        return compact, "retrieve using claim keywords"
    return text, "expand using alternate retrieval policy"


def decision(documents: list, threshold: float) -> tuple[str, float | None, dict]:
    directional = [doc for doc in documents if doc.label != "NEI" and doc.confidence >= threshold]
    labels = {doc.label for doc in directional}
    label = aggregate_label(labels)
    groups = {label: [doc.doc_id for doc in directional if doc.label == label]
              for label in ("SUPPORT", "CONTRADICT")}
    if label in groups:
        return label, max(doc.confidence for doc in directional), groups
    return "NEI", None, groups


def audit(claim: str, index, scorer, threshold: float, budget: Budget = Budget(),
          method: str = "hybrid", rerank: bool = True, agentic: bool = True) -> dict:
    """Run a shared first pass, then use the assessed evidence to plan bounded follow-up."""
    claim = " ".join(claim.split())
    if not claim or len(claim) > 4000 or not 0.0 <= threshold <= 1.0:
        raise ValueError("Enter a nonempty claim of at most 4,000 characters and a valid threshold")
    started = perf_counter()
    trace: list[dict] = []

    def record(action: str, **fields):
        trace.append({"step": len(trace) + 1, "action": action, **fields})

    record("analyze_claim", keywords=list(dict.fromkeys(word for word in words(claim) if word not in STOP))[:24])
    record("plan", method=method, reranking=rerank, budget=asdict(budget), threshold=threshold, agentic=agentic)
    checked = []
    seen: set[int] = set()
    all_candidates: set[int] = set()
    query, rationale = claim, "initial scientific claim"
    rounds = budget.max_rounds if agentic else 1
    label, confidence, groups = decision(checked, threshold)
    stop = "round_limit" if agentic else "single_pass"
    for round_no in range(rounds):
        policy = "bm25" if round_no == 2 and query == claim and method == "hybrid" else method
        hits = [hit for hit in index.search(query, budget.candidate_pool, method=policy) if hit.doc_id not in seen]
        all_candidates.update(hit.doc_id for hit in hits)
        record("retrieve", round=round_no + 1, query=query, reason=rationale, method=policy,
               documents=[asdict(hit) for hit in hits])
        if rerank:
            hits = scorer.rerank(hits)
            record("rerank", round=round_no + 1, document_ids=[hit.doc_id for hit in hits])
        allowed = budget.initial_docs if round_no == 0 else min(
            budget.initial_docs, budget.max_docs - len(seen),
        )
        selected = hits[:allowed]
        if not selected:
            if round_no + 1 < rounds:
                query = claim
                rationale = "try an alternate strategy after finding no unassessed document"
                record("plan_follow_up", round=round_no + 2, query=query, reason=rationale)
                continue
            stop = "candidate_pool_exhausted"
            break
        results = scorer.verify(selected)
        checked.extend(results)
        seen.update(hit.doc_id for hit in selected)
        record("select_evidence", round=round_no + 1,
               evidence={str(doc.doc_id): [item.index for item in doc.evidence] for doc in results})
        record("verify", round=round_no + 1,
               predictions={str(doc.doc_id): {"label": doc.label, "confidence": doc.confidence} for doc in results})
        label, confidence, groups = decision(checked, threshold)
        if all(groups.values()):
            stop = "conflicting_model_signals"
            break
        if len(seen) >= budget.max_docs:
            stop = "document_budget"
            break
        if round_no + 1 < rounds:
            query, rationale = counter_query(claim, label, round_no + 1)
            record("plan_follow_up", round=round_no + 2, query=query, reason=rationale)
    record("stop", reason=stop, decision=label)
    return {
        "claim": claim, "label": label, "confidence": confidence, "threshold": threshold,
        "abstained": label == "NEI", "conflicting_model_signals": all(groups.values()), "directional_sources": groups,
        "documents": [asdict(doc) | {"source": f"https://www.semanticscholar.org/search?q={quote_plus(doc.title)}"}
                      for doc in checked],
        "action_trace": trace, "stop_reason": stop, "latency_seconds": perf_counter() - started,
        "assessed_documents": len(seen), "candidate_documents": len(all_candidates),
    }
