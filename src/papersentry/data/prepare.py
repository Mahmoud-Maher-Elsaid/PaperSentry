"""Reproducible extraction, leakage audit, and profile-specific manifests."""

import hashlib
import logging
import random
from collections import Counter, defaultdict
from dataclasses import asdict
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

from papersentry.data.archives import extract_selected
from papersentry.data.schema import claim_label, claims, corpus, linked_documents, pubmed, words
from papersentry.utils.paths import local, read_json, sha256, write_json, write_lines

PUBLIC = {"train": "train/train.txt", "validation": "dev.txt", "final": "test.txt"}
SCI = ("corpus", "claims_train", "claims_dev", "claims_test")
LOGGER = logging.getLogger(__name__)


def component_ids(rows: list[dict], group_documents: bool = True) -> dict[int, int]:
    """Connect repeated claims and, optionally, claims with shared source documents."""
    parent = {row["id"]: row["id"] for row in rows}

    def root(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def merge(left: int, right: int) -> None:
        left, right = sorted((root(left), root(right)))
        parent[right] = left

    owners: dict[int, int] = {}
    for i, row in enumerate(rows):
        cid = row["id"]
        if group_documents:
            for doc in linked_documents(row):
                merge(cid, owners.setdefault(doc, cid))
        for prior in rows[:i]:
            if similar_claim(row["claim"], prior["claim"]):
                merge(cid, prior["id"])
    return {cid: root(cid) for cid in parent}


@lru_cache(maxsize=4096)
def _claim_tokens(text: str) -> tuple[tuple[str, ...], Counter]:
    tokens = tuple(words(text))
    return tokens, Counter(tokens)


def similar_claim(left: str, right: str) -> bool:
    a, counts_a = _claim_tokens(left)
    b, counts_b = _claim_tokens(right)
    if a == b:
        return True
    if not a or not b or min(len(a), len(b)) / max(len(a), len(b)) < 0.88:
        return False
    overlap = sum(min(counts_a[token], counts_b[token]) for token in counts_a.keys() & counts_b.keys())
    if 2 * overlap / (len(a) + len(b)) < 0.92:
        return False
    return SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.92


def scifact_split(training: list[dict], final: list[dict], seed: int) -> tuple[list, list, dict]:
    removed = {row["id"] for row in training if any(
        similar_claim(row["claim"], other["claim"]) for other in final
    )}
    clean = [row for row in training if row["id"] not in removed]
    groups = defaultdict(list)
    assignments = component_ids(clean)
    for row in clean:
        groups[assignments[row["id"]]].append(row)
    rng = random.Random(seed)
    ordered = sorted(groups)
    rng.shuffle(ordered)
    target = max(1, round(len(clean) * 0.20))
    chosen: set[int] = set()
    size = 0
    order = [key for key in ordered if len(groups[key]) <= target]
    for key in order:
        if size >= target:
            break
        chosen.add(key)
        size += len(groups[key])
    fit = [row for row in clean if assignments[row["id"]] not in chosen]
    val = [row for row in clean if assignments[row["id"]] in chosen]
    if not fit or not val:
        raise ValueError("Cannot establish independent SciFact training and validation groups")
    def group_docs(rows: list[dict]) -> set[int]:
        return set().union(*(linked_documents(row) for row in rows))

    overlap = group_docs(fit) & group_docs(val)
    if overlap:
        raise ValueError("SciFact internal document groups leaked")
    return fit, val, {
        "removed_cross_final_claim_ids": sorted(removed),
        "internal_document_overlap": len(overlap),
        "fit_final_shared_documents": len(group_docs(fit) & group_docs(final)),
        "validation_final_shared_documents": len(group_docs(val) & group_docs(final)),
        "training_group_count": len(groups),
        "largest_training_group": max(map(len, groups.values())),
    }


def _fingerprint(sentences: tuple[str, ...]) -> tuple[bytes, tuple[int, ...]]:
    tokens = words(" ".join(sentences))
    exact = hashlib.sha256(" ".join(tokens).encode()).digest()
    shingles = {
        int.from_bytes(hashlib.blake2b(" ".join(tokens[i:i + 4]).encode(), digest_size=8).digest(), "big")
        for i in range(max(1, len(tokens) - 3))
    }
    return exact, tuple(sorted(shingles)[:12])


def pubmed_audit(paths: dict, limits: dict, seed: int) -> tuple[dict, dict]:
    """Look for exact duplicates and report approximate cross-split resemblance."""
    seen_ids: dict[str, str] = {}
    seen_exact: dict[bytes, str] = {}
    sketch_buckets: dict[int, list[tuple[str, tuple[int, ...]]]] = defaultdict(list)
    selected, audit = {}, {}
    rng = random.Random(seed)
    for split in ("final", "validation", "train"):
        ids = []
        summary = Counter()
        roles = Counter()
        for abstract in pubmed(paths[split]):
            exact, sketch = _fingerprint(abstract.sentences)
            summary["abstracts"] += 1
            summary["sentences"] += len(abstract.sentences)
            roles.update(abstract.roles)
            prior_id = seen_ids.setdefault(abstract.pmid, split)
            prior_text = seen_exact.get(exact)
            if prior_text == split:
                summary["within_split_exact_matches"] += 1
            elif prior_text is None:
                seen_exact[exact] = split
                prior_text = split
            if prior_id != split or prior_text != split:
                summary["excluded_cross_split_exact"] += 1
                continue
            if len(sketch) >= 8:
                bucket = sketch_buckets[sketch[0]]
                near = any(prior != split and len(set(old).intersection(sketch)) >= 10 for prior, old in bucket)
                if near:
                    summary["cross_split_sketch_matches"] += 1
                    continue
                if len(bucket) < 24:
                    bucket.append((split, sketch))
                else:
                    summary["capped_sketch_buckets"] += 1
            ids.append(abstract.pmid)
        limit = limits[split]
        selected[split] = set(rng.sample(ids, limit)) if 0 < limit < len(ids) else set(ids)
        audit[split] = dict(summary) | {"role_counts": dict(roles), "selected_abstracts": len(selected[split])}
        LOGGER.info("PubMed %s audit: %s", split, audit[split])
    return selected, audit


def _slice(rows: list[dict], limit: int, seed: int) -> list[dict]:
    if not 0 < limit < len(rows):
        return rows
    rng = random.Random(seed)
    order = rng.sample(rows, len(rows))
    representatives = {}
    for row in order:
        representatives.setdefault(claim_label(row), row["id"])
    ids = set(representatives.values())
    ids.update(row["id"] for row in [r for r in order if r["id"] not in ids][:max(0, limit - len(ids))])
    return [row for row in rows if row["id"] in ids]


def prepare(profile: str, config: dict) -> dict:
    root = local("data", "raw")
    pub_archive = local("data", "archives", "archive (4).zip")
    sci_archive = local("data", "archives", "data.tar.gz")
    pub_members = {f"PubMed_200k_RCT/{name}": f"{split}.txt" for split, name in PUBLIC.items()}
    sci_members = {f"data/{name}.jsonl": f"{name}.jsonl" for name in SCI}
    pub_raw = extract_selected(pub_archive, root / "pubmed", pub_members)
    sci_raw = extract_selected(sci_archive, root / "scifact", sci_members)
    sci_paths = {name: sci_raw[f"data/{name}.jsonl"] for name in SCI}
    documents = corpus(sci_paths["corpus"])
    official = {split: claims(sci_paths[f"claims_{split}"], documents, split != "test")
                for split in ("train", "dev", "test")}
    id_sets = [{row["id"] for row in rows} for rows in official.values()]
    if sum(map(len, id_sets)) != len(set.union(*id_sets)):
        raise ValueError("SciFact official claim IDs overlap")
    seed = config["seed"]
    train, validation, sci_audit = scifact_split(official["train"], official["dev"], seed)
    sci_sets = {
        "train": _slice(train, config["sci_train"], seed),
        "validation": _slice(validation, config["sci_eval"], seed + 1),
        "final": _slice(official["dev"], config["sci_eval"], seed + 2),
    }
    pub_paths = {split: pub_raw[f"PubMed_200k_RCT/{name}"] for split, name in PUBLIC.items()}
    limits = {"train": config["pub_train"], "validation": config["pub_eval"], "final": config["pub_eval"]}
    pub_ids, pub_audit = pubmed_audit(pub_paths, limits, seed)
    output = local("data", "processed", profile)
    files = {"corpus": sci_paths["corpus"]}
    for split, selected in pub_ids.items():
        path = output / f"pubmed_{split}.jsonl"
        write_lines(path, [asdict(row) for row in pubmed(pub_paths[split]) if row.pmid in selected])
        files[f"pubmed_{split}"] = path
        path = output / f"scifact_{split}.jsonl"
        write_lines(path, sci_sets[split])
        files[f"scifact_{split}"] = path
    base = local()
    def record(path: Path) -> dict:
        return {"path": path.relative_to(base).as_posix(), "bytes": path.stat().st_size, "sha256": sha256(path)}

    result = {
        "schema": 1, "profile": profile, "data_config": {key: config[key] for key in
            ("seed", "pub_train", "pub_eval", "sci_train", "sci_eval")},
        "archives": {p.name: record(p) for p in (pub_archive, sci_archive)},
        "members": {name: record(path) for name, path in (pub_raw | sci_raw).items()},
        "files": {name: record(path) for name, path in files.items()},
        "pubmed_audit": pub_audit,
        "scifact_audit": sci_audit | {
            "corpus_documents": len(documents),
            "official_counts": {split: len(rows) for split, rows in official.items()},
            "label_counts": {split: dict(Counter(map(claim_label, rows))) for split, rows in sci_sets.items()},
            "external_test_has_local_gold": False,
        },
    }
    write_json(local("data", "manifests", f"{profile}.json"), result)
    return result


def verified_manifest(profile: str, config: dict) -> tuple[dict, dict]:
    manifest = read_json(local("data", "manifests", f"{profile}.json"))
    if (manifest["schema"] != 1 or manifest["profile"] != profile
            or any(config[key] != value for key, value in manifest["data_config"].items())):
        raise ValueError("Prepared data belongs to another profile or sampling configuration")
    paths = {name: local(info["path"]) for name, info in manifest["files"].items()}
    for name, path in paths.items():
        if sha256(path) != manifest["files"][name]["sha256"]:
            raise ValueError(f"Processed data failed integrity verification: {path}")
    return manifest, paths
