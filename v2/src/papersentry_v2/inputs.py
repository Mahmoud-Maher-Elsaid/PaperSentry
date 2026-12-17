"""Frozen STANDARD inputs, measured capacity planning, and V2 evidence supervision."""

import logging
import math
import random
from collections import Counter
from dataclasses import asdict, dataclass
from statistics import median

from papersentry.data.prepare import PUBLIC, pubmed_audit
from papersentry.data.schema import LABELS, linked_documents, pubmed, words
from papersentry.models.examples import Example
from papersentry.retrieval.index import BM25
from papersentry.utils.paths import json_lines, local, read_json, write_lines
from papersentry.utils.runtime import assets
from papersentry_v2.context import baseline, contained, file_record, seal_input, source_fingerprints, verified

LOGGER = logging.getLogger(__name__)


def capacity(results: dict, cfg: dict, minutes: float, requested: int | None = None) -> dict:
    """Scale measured contextual SciBERT epoch times and leave conservative execution margin."""
    if not math.isfinite(minutes) or minutes <= 0:
        raise ValueError("Budget must be positive.")
    standard_n = results["data"]["pubmed_audit"]["train"]["selected_abstracts"]
    observed = results["training"]
    role_times = [e["training_seconds"] for e in observed["scibert_context"]["history"]]
    per_abstract = median(role_times) / standard_n
    # The V1 timings exclude validation and checkpoint I/O. Model/data changes add uncertainty.
    safety = 1.30
    scifact_minutes = 20
    planned_epochs = 8
    candidates = sorted({n for n in (cfg["pubmed_ceiling"], 10000, 8000, 6000, 4000, standard_n)
                         if standard_n <= n <= cfg["pubmed_ceiling"]}, reverse=True)
    if not candidates:
        raise ValueError("The PubMed ceiling is below the original STANDARD training sample.")
    if requested is not None and not standard_n <= requested <= cfg["pubmed_ceiling"]:
        raise ValueError(f"PubMed size must be between {standard_n} and {cfg['pubmed_ceiling']}.")
    def basis(abstracts: int) -> float:
        return per_abstract * abstracts * safety / 60

    target = requested or next((n for n in candidates if basis(n) * planned_epochs + scifact_minutes <= minutes),
                               candidates[-1])
    gib = 2**30
    peaks = {name: max((e["peak_reserved_gpu_bytes"] or 0 for e in observed[name]["history"]), default=0) / gib
             for name in ("scibert_context", "verifier", "ranker")}
    return {
        "pubmed_abstracts": target, "standard_pubmed_abstracts": standard_n,
        "standard_contextual_epoch_seconds": role_times, "standard_peak_reserved_gib": peaks,
        "projected_pubmed_epoch_minutes": round(basis(target), 1),
        "projected_six_epoch_training_minutes": round(6 * basis(target) + scifact_minutes, 1),
        "projected_twelve_epoch_training_minutes": round(12 * basis(target) + scifact_minutes, 1),
        "planning_epochs": planned_epochs, "fits_planning_budget": basis(target) * planned_epochs + scifact_minutes <= minutes,
        "training_budget_minutes": minutes, "v2_storage_headroom_gib": 12,
        "estimate_assumptions": "V1 measured GPU step time scales with abstracts; 30% epoch margin and 20 min SciFact allowance.",
    }


def prepare(folder, cfg: dict, minutes: float, requested: int | None = None, scifact_only: bool = False) -> dict:
    """Reapply the frozen abstract exclusion policy and extend the existing training sample."""
    results, standard, reference = baseline()
    plan = capacity(results, cfg, minutes, requested)
    files = dict(standard["files"])
    if not scifact_only:
        LOGGER.info("Auditing PubMed abstract eligibility; STANDARD data is read-only")
        raw = {split: verified(standard["members"][f"PubMed_200k_RCT/{name}"]) for split, name in PUBLIC.items()}
        selected, audit = pubmed_audit(raw, dict.fromkeys(raw, 0), cfg["seed"])
        for split in ("validation", "final"):
            frozen = {row["pmid"] for row in json_lines(verified(files[f"pubmed_{split}"]))}
            if selected[split] != frozen:
                raise ValueError(f"PubMed {split} population differs from STANDARD.")
        original = {row["pmid"] for row in json_lines(verified(files["pubmed_train"]))}
        eligible = selected["train"]
        if not original <= eligible:
            raise ValueError("Original PubMed training sample no longer passes the frozen audit.")
        target = plan["pubmed_abstracts"]
        extra = random.Random(cfg["seed"] + 2).sample(sorted(eligible - original), target - len(original))
        include = original | set(extra)
        path = contained(folder, "data", "pubmed_train.jsonl")
        rows = [asdict(abstract) for abstract in pubmed(raw["train"]) if abstract.pmid in include]
        if len(rows) != target:
            raise ValueError("Unexpected size of V2 PubMed training set.")
        write_lines(path, rows)
        files["pubmed_train"] = file_record(path)
    else:
        audit = {}
    paths = {key: verified(files[key]) for key in ("corpus", "scifact_train", "scifact_validation")}
    train, val = (json_lines(paths[key]) for key in ("scifact_train", "scifact_validation"))
    if {row["id"] for row in train} & {row["id"] for row in val}:
        raise ValueError("SciFact train and selection claims overlap.")
    train_docs = set().union(*(linked_documents(row) for row in train))
    val_docs = set().union(*(linked_documents(row) for row in val))
    if train_docs & val_docs:
        raise ValueError("SciFact training and internal validation linked documents overlap.")
    return seal_input(folder, {
        "schema": 1, "experiment": "PaperSentry V2", "run_id": folder.name,
        "standard": reference, "config": cfg, "plan": plan, "scifact_only": scifact_only,
        "pubmed_audit": audit, "files": files, "sources": source_fingerprints(), "assets": assets(verify=True),
        "selection_split": "frozen STANDARD internal validation",
        "official_final_use": "exploratory follow-up only",
    })


@dataclass(frozen=True)
class WeightedExample(Example):
    weight: float = 1.0
    source: str = "gold"


def evidence_span(doc: dict, indices: list[int]) -> str:
    return " [SEP] ".join(doc["abstract"][i] for i in sorted(set(indices)))


def _jaccard(left: set[str], right: set[str]) -> float:
    return len(left & right) / max(1, len(left | right))


class HardMiner:
    """Search only abstracts linked by SciFact training annotations."""

    def __init__(self, rows: list[dict], documents: dict[int, dict]):
        ids = set().union(*(linked_documents(row) for row in rows))
        texts = {doc: " ".join([documents[doc]["title"], *documents[doc]["abstract"]]) for doc in ids}
        self.index = BM25(texts)
        self.tokens = {doc: set(words(text)) for doc, text in texts.items()}
        self.titles = {doc: tuple(words(documents[doc]["title"])) for doc in ids}

    def candidates(self, claim: str, own_docs: set[int], limit: int = 2) -> tuple[list[int], int]:
        chosen, ambiguous = [], 0
        for hit in self.index.search(claim, 30):
            doc = hit.doc_id
            if doc in own_docs or hit.score <= 0:
                continue
            if any(self.titles[doc] == self.titles[ref] or _jaccard(self.tokens[doc], self.tokens[ref]) >= 0.60
                   for ref in own_docs):
                ambiguous += 1
                continue
            chosen.append(doc)
            if len(chosen) == limit:
                break
        return chosen, ambiguous


def scifact_supervision(rows: list[dict], documents: dict[int, dict], seed: int, training: bool) -> dict:
    """Use directional rationales, evidence-absent cited pairs, and uncertainty-weighted ranking negatives."""
    miner = HardMiner(rows, documents) if training else None
    verify, rank = [], []
    counts = Counter()
    for row in rows:
        cid = str(row["id"])
        claim = row["claim"]
        rng = random.Random(seed + row["id"])
        own = linked_documents(row)
        for doc in sorted(own):
            abstract = documents[doc]["abstract"]
            gold = row["evidence"].get(str(doc), [])
            marked = {i for item in gold for i in item["sentences"]}
            unmarked = sorted(set(range(len(abstract))) - marked)
            for item in gold:
                indices = item["sentences"]
                label = LABELS.index(item["label"])
                verify.append(WeightedExample(claim, label, cid, pair=evidence_span(documents[doc], indices)))
                if training and len(indices) < 3 and unmarked:
                    augmented = [*indices, rng.choice(unmarked)]
                    verify.append(WeightedExample(
                        claim, label, cid, pair=evidence_span(documents[doc], augmented), weight=0.55,
                        source="rationale_with_context",
                    ))
            if not row["evidence"] and not gold and unmarked:
                lexical = BM25({i: abstract[i] for i in unmarked})
                indices = [hit.doc_id for hit in lexical.search(claim, min(3, len(unmarked)))]
                verify.append(WeightedExample(claim, 0, cid, pair=evidence_span(documents[doc], indices),
                                              weight=0.65, source="cited_evidence_absent"))
            for i in sorted(marked):
                rank.append(WeightedExample(claim, 1, cid, pair=abstract[i]))
            if marked or not row["evidence"]:
                for i in rng.sample(unmarked, min(4, len(unmarked))):
                    rank.append(WeightedExample(claim, 0, cid, pair=abstract[i], weight=0.45,
                                                source="unmarked_cited_sentence"))
        if miner is not None:
            candidates, skipped = miner.candidates(claim, own)
            counts["near_duplicate_candidates_skipped"] += skipped
            for doc in candidates:
                counts["mined_unjudged_documents"] += 1
                abstract = documents[doc]["abstract"]
                local_index = BM25(dict(enumerate(abstract)))
                for hit in local_index.search(claim, min(2, len(abstract))):
                    if hit.score > 0:
                        # Unjudged hits only inform relevance, with a low weight.
                        rank.append(WeightedExample(claim, 0, cid, pair=abstract[hit.doc_id], weight=0.20,
                                                    source="mined_unjudged_sentence"))
    if not verify or not rank:
        raise ValueError("SciFact supervision is empty.")
    return {"verifier": verify, "ranker": rank, "mining": dict(counts)}


def imbalance(rows: list[WeightedExample], classes: int) -> dict:
    counts = Counter(row.label for row in rows)
    effective = Counter()
    for row in rows:
        effective[row.label] += row.weight
    if any(not effective[label] for label in range(classes)):
        raise ValueError("Training requires examples from every class.")
    average = sum(effective.values()) / classes
    weights = [max(0.65, min(1.65, math.sqrt(average / effective[label]))) for label in range(classes)]
    return {"raw_counts": [counts[i] for i in range(classes)],
            "effective_counts": [effective[i] for i in range(classes)], "loss_weights": weights}


def existing_assets(manifest: dict) -> dict:
    current = assets(verify=True)
    if current != manifest["assets"] or read_json(local("models", "assets.json")) != current:
        raise ValueError("Model assets differ from the V2 data manifest.")
    return current
