"""Strict PubMed RCT and SciFact readers and relationship labels."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from papersentry.utils.paths import json_lines

ROLES = ("BACKGROUND", "OBJECTIVE", "METHODS", "RESULTS", "CONCLUSIONS")
LABELS = ("NEI", "SUPPORT", "CONTRADICT")
WORD = re.compile(r"(?u)\b\w+\b")


def words(text: str) -> list[str]:
    return WORD.findall(text.casefold())


@dataclass(frozen=True)
class Abstract:
    pmid: str
    sentences: tuple[str, ...]
    roles: tuple[str, ...]


def pubmed(path: Path) -> Iterator[Abstract]:
    pmid = None
    sentences: list[str] = []
    roles: list[str] = []
    seen = set()
    with path.open(encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            if line.startswith("###"):
                if pmid is not None:
                    if not sentences:
                        raise ValueError(f"Empty abstract {pmid}")
                    yield Abstract(pmid, tuple(sentences), tuple(roles))
                pmid = line[3:].strip()
                if not re.fullmatch(r"[0-9]+", pmid) or pmid in seen:
                    raise ValueError(f"{path.name}:{number}: duplicate or malformed PMID")
                seen.add(pmid)
                sentences, roles = [], []
                continue
            role, _, sentence = line.partition("\t")
            if pmid is None or role not in ROLES or not sentence.strip():
                raise ValueError(f"{path.name}:{number}: malformed tagged sentence")
            sentences.append(sentence.strip())
            roles.append(role)
    if not pmid or not sentences:
        raise ValueError(f"Missing final abstract in {path}")
    yield Abstract(pmid, tuple(sentences), tuple(roles))


def _string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def corpus(path: Path) -> dict[int, dict]:
    result: dict[int, dict] = {}
    for row in json_lines(path):
        doc = row.get("doc_id")
        abstract = row.get("abstract")
        if (
            type(doc) is not int or doc <= 0 or doc in result or not _string(row.get("title"))
            or not isinstance(abstract, list) or not abstract or not all(map(_string, abstract))
            or type(row.get("structured")) is not bool
        ):
            raise ValueError(f"Malformed SciFact document: {doc}")
        result[doc] = row
    if not result:
        raise ValueError("SciFact corpus is empty")
    return result


def claims(path: Path, documents: dict[int, dict], labeled: bool) -> list[dict]:
    rows = json_lines(path)
    seen = set()
    for row in rows:
        cid = row.get("id")
        if type(cid) is not int or cid in seen or not _string(row.get("claim")):
            raise ValueError(f"Malformed SciFact claim: {cid}")
        seen.add(cid)
        if not labeled:
            if "evidence" in row or "cited_doc_ids" in row:
                raise ValueError(f"Unexpected annotations in public test claim {cid}")
            continue
        cited, evidence = row.get("cited_doc_ids"), row.get("evidence")
        if (
            not isinstance(cited, list) or not isinstance(evidence, dict)
            or any(type(doc) is not int or doc not in documents for doc in cited)
        ):
            raise ValueError(f"Invalid annotations in claim {cid}")
        for doc, rationales in evidence.items():
            if not doc.isdecimal() or str(int(doc)) != doc or int(doc) not in documents:
                raise ValueError(f"Unknown evidence document {doc}")
            if not isinstance(rationales, list) or not rationales:
                raise ValueError(f"Empty evidence set list in claim {cid}")
            size = len(documents[int(doc)]["abstract"])
            for rationale in rationales:
                idx = rationale.get("sentences")
                if (
                    rationale.get("label") not in LABELS[1:]
                    or not isinstance(idx, list) or not idx
                    or any(type(i) is not int or not 0 <= i < size for i in idx)
                    or len(set(idx)) != len(idx)
                ):
                    raise ValueError(f"Invalid evidence rationale in claim {cid}, document {doc}")
    if not rows:
        raise ValueError(f"No claims in {path}")
    return rows


def aggregate_label(labels: set[str]) -> str:
    directional = labels.intersection(LABELS[1:])
    if len(directional) == 1:
        return next(iter(directional))
    return "MIXED" if directional else "NEI"


def claim_label(row: dict) -> str:
    return aggregate_label({e["label"] for sets in row["evidence"].values() for e in sets})


def linked_documents(row: dict) -> set[int]:
    return set(row["cited_doc_ids"]) | {int(doc) for doc in row["evidence"]}
