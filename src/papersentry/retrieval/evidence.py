"""Sentence relevance, bounded cross-encoder reranking, and document verification."""

from dataclasses import dataclass

from papersentry.data.schema import LABELS
from papersentry.models.examples import Example, evidence_text
from papersentry.retrieval.index import Hit


@dataclass(frozen=True)
class SentenceHit:
    index: int
    score: float
    text: str


@dataclass(frozen=True)
class DocumentEvidence:
    doc_id: int
    title: str
    retrieval_score: float
    evidence: list[SentenceHit]
    label: str
    confidence: float
    probabilities: dict[str, float]


class ClaimScorer:
    """Cache sentence scores within one claim across retrieval conditions."""

    def __init__(self, claim: str, documents: dict[int, dict], ranker, verifier, sentences_per_doc: int = 3):
        self.claim = claim
        self.documents = documents
        self.ranker = ranker
        self.verifier = verifier
        self.k = sentences_per_doc
        self._ranked: dict[int, list[SentenceHit]] = {}
        self._verified: dict[int, dict[str, float]] = {}

    def rank(self, ids: list[int]) -> dict[int, list[SentenceHit]]:
        missing = list(dict.fromkeys(doc for doc in ids if doc not in self._ranked))
        pairs = [(doc, i, text) for doc in missing for i, text in enumerate(self.documents[doc]["abstract"])]
        if pairs:
            probabilities = self.ranker.probabilities(
                [Example(self.claim, 0, str(doc), pair=text) for doc, _, text in pairs],
            )[:, 1]
            for (doc, i, text), prob in zip(pairs, probabilities, strict=True):
                self._ranked.setdefault(doc, []).append(SentenceHit(i, float(prob), text))
            for doc in missing:
                self._ranked[doc].sort(key=lambda item: (-item.score, item.index))
        return {doc: self._ranked[doc] for doc in ids}

    def rerank(self, hits: list[Hit]) -> list[Hit]:
        """Order the incoming candidates by the strongest sentence relevance per abstract."""
        ranked = self.rank([hit.doc_id for hit in hits])
        return sorted(hits, key=lambda hit: -ranked[hit.doc_id][0].score)

    def verify(self, hits: list[Hit]) -> list[DocumentEvidence]:
        ranked = self.rank([hit.doc_id for hit in hits])
        missing = [hit.doc_id for hit in hits if hit.doc_id not in self._verified]
        if missing:
            examples = [Example(
                self.claim, 0, str(doc),
                pair=evidence_text(self.documents[doc], [item.index for item in ranked[doc][:self.k]]),
            ) for doc in missing]
            probs = self.verifier.probabilities(examples)
            for doc, row in zip(missing, probs, strict=True):
                self._verified[doc] = {label: float(prob) for label, prob in zip(LABELS, row, strict=True)}
        results = []
        for hit in hits:
            probs = self._verified[hit.doc_id]
            label = max(probs, key=probs.get)
            results.append(DocumentEvidence(
                hit.doc_id, self.documents[hit.doc_id]["title"], hit.score,
                sorted(ranked[hit.doc_id][:self.k], key=lambda item: item.index), label, probs[label], probs,
            ))
        return results
