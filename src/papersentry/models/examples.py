"""Examples shared by the baselines, neural models, and evaluations."""

import random
from dataclasses import dataclass

from papersentry.data.schema import LABELS, ROLES, linked_documents


@dataclass(frozen=True)
class Example:
    text: str
    label: int
    unit: str
    pair: str = ""
    previous: str = ""
    following: str = ""
    position: float = 0.0


def role_examples(rows: list[dict]) -> list[Example]:
    examples = []
    for row in rows:
        sentences = row["sentences"]
        for i, (text, role) in enumerate(zip(sentences, row["roles"], strict=True)):
            examples.append(Example(
                text, ROLES.index(role), row["pmid"],
                previous=sentences[i - 1] if i else "",
                following=sentences[i + 1] if i + 1 < len(sentences) else "",
                position=i / max(1, len(sentences) - 1),
            ))
    return examples


def evidence_text(doc: dict, indices: list[int]) -> str:
    return " ".join(doc["abstract"][i] for i in sorted(set(indices)))


def scifact_examples(rows: list[dict], corpus: dict[int, dict], seed: int) -> tuple[list, list]:
    """Build gold pair supervision and deterministic weak negatives."""
    verify, rank = [], []
    docs = sorted(corpus)
    for row in rows:
        cid = str(row["id"])
        text = row["claim"]
        rng = random.Random(seed + row["id"])
        linked = linked_documents(row)
        remaining = [doc for doc in docs if doc not in linked]
        sampled = rng.sample(remaining, min(len(remaining), 2 if not linked else 1))
        for doc in sorted(linked) + sampled:
            abstract = corpus[doc]["abstract"]
            gold = row["evidence"].get(str(doc), [])
            annotated = {i for item in gold for i in item["sentences"]}
            for item in gold:
                verify.append(Example(text, LABELS.index(item["label"]), cid,
                                      pair=evidence_text(corpus[doc], item["sentences"])))
            non_gold = sorted(set(range(len(abstract))) - annotated)
            if not gold and non_gold:
                picks = sorted(rng.sample(non_gold, min(2, len(non_gold))))
                verify.append(Example(text, 0, cid, pair=evidence_text(corpus[doc], picks)))
            for i in sorted(annotated) + sorted(rng.sample(non_gold, min(4, len(non_gold)))):
                rank.append(Example(text, int(i in annotated), cid, pair=abstract[i]))
    return verify, rank
