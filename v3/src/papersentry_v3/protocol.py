"""Build and verify protocol artefacts: groups, component audit, reserve seal, folds, PubMed seal, dry run.

Committed outputs (v3/protocol/) contain claim or abstract identifiers, hashes and aggregate counts only.
"""

import random
import re
from collections import Counter
from datetime import UTC, datetime

import numpy as np

from papersentry.data.schema import linked_documents, pubmed
from papersentry.utils.paths import json_lines, local, read_json, sha256
from papersentry_v3 import ai_review, audits, contradictions, folds, grouping, seal, supervision
from papersentry_v3.access import RESERVE, claim_label, shared_corpus, t1_all, training_pool
from papersentry_v3.paths import (
    EXPLORATORY,
    PRIVATE_AUDITS,
    PUBMED_TRAIN_RAW,
    PUBMED_USED,
    T1_SCIFACT,
    config,
    contained,
    digest,
    fingerprint,
    write_protocol,
)

RULES_A = ("lexical", "negation", "embedding")
RULES_B = (*RULES_A, "documents")
AUDIT_BINS = [(0.55, 0.60), (0.60, 0.65), (0.65, 0.75), (0.75, 0.85), (0.85, 1.01)]
PUBMED_SEAL = "pubmed-sealed-slice"


def _similarity(rows: list[dict]) -> np.ndarray:
    from papersentry_v3.embed import encode

    vectors = encode([row["claim"] for row in rows])
    return vectors @ vectors.T


def _group_digest(groups: dict) -> str:
    fields = {key: groups[key] for key in ("threshold", "inputs", "A", "B")}
    if groups.get("confirmation"):
        fields["confirmation"] = groups["confirmation"]
    return digest(fields)


def build_groups(threshold: float | None = None, status: str | None = None) -> dict:
    """Build provisional groups; only validated adjudication can finalise them."""
    if (status or "").strip().lower().startswith("confirmed"):
        raise PermissionError("Groups are confirmed only by 'confirm-grouping' from a validated audit.")
    path = contained("protocol", "groups.json")
    if path.exists() and read_json(path).get("confirmation"):
        raise PermissionError("Confirmed groups are frozen. Provisional construction cannot overwrite them.")
    result = _calculate_groups(threshold, status, None, [])
    _publish_groups(result)
    return result


def _calculate_groups(threshold: float | None, status: str | None, confirmation: dict | None,
                      protected: list[tuple[int, int]]) -> dict:
    cfg = config()
    threshold = cfg["embedding_threshold"] if threshold is None else threshold
    rows = t1_all()
    labels = {row["id"]: claim_label(row) for row in rows}
    edges = grouping.claim_edges(rows, _similarity(rows), threshold)
    rules_a, rules_b = RULES_A, RULES_B
    if protected:
        edges["ai_protection"] = protected
        rules_a = (*rules_a, "ai_protection")
        rules_b = (*rules_b, "ai_protection")
    a = grouping.build_groups(rows, edges, rules_a)
    b = grouping.build_groups(rows, edges, rules_b)
    audit = {name: grouping.component_audit(rows, g["assignment"], edges, rules, labels,
                                            cfg["giant_component_fraction"])
             for name, g, rules in (("A", a, rules_a), ("B", b, rules_b))}
    result = {"threshold": threshold, "threshold_status": status or cfg["embedding_threshold_status"],
              "inputs": fingerprint(list(T1_SCIFACT)), "embedding_asset": "models/assets.json:dense",
              "edge_counts": {k: len(v) for k, v in edges.items()},
              "A": {"rules": list(rules_a), "effective_merges": a["effective_merges"],
                    "assignment": {str(k): v for k, v in sorted(a["assignment"].items())}},
              "B": {"rules": list(rules_b), "effective_merges": b["effective_merges"],
                    "assignment": {str(k): v for k, v in sorted(b["assignment"].items())}}}
    result["confirmation"] = confirmation
    result["digest"] = _group_digest(result)
    return {"groups": result, "audit": audit}


def _publish_groups(result: dict) -> None:
    write_protocol("groups.json", result["groups"])
    write_protocol("component_audit.json", result["audit"] | {"groups_digest": result["groups"]["digest"]})


def _groups(name: str) -> dict:
    data = read_json(contained("protocol", "groups.json"))
    return {int(k): v for k, v in data[name]["assignment"].items()}


def build_reserve() -> dict:
    """Seal whole Protocol-B groups (hence disjoint under A and B) as the fallback confirmatory reserve."""
    cfg = config()
    rows = t1_all()
    labels = {row["id"]: claim_label(row) for row in rows}
    groups = read_json(contained("protocol", "groups.json"))
    chosen = folds.reserve(_groups("B"), labels, cfg["reserve_fraction"], cfg["seed"])
    return seal.register(RESERVE, {
        "kind": "scifact claim ids (fallback confirmatory reserve; labels not stored here)",
        "ids": chosen, "count": len(chosen), "label_counts": dict(Counter(labels[i] for i in chosen)),
        "groups_digest": groups["digest"], "grouping": "Protocol B (claims + shared documents)",
        "inputs": groups["inputs"], "release_rule": "DECISION_LOG D-020",
    })


def build_folds() -> dict:
    groups = read_json(contained("protocol", "groups.json"))
    out = _calculate_folds(groups)
    if groups.get("confirmation"):
        verify_folds(groups, out)
    for name, result in out.items():
        write_protocol(f"folds_{name}.json", result)
    return {name: result["balance"] for name, result in out.items()}


def fold_digest(record: dict) -> str:
    return digest({key: record[key] for key in ("protocol", "groups_digest", "fold_of")})


def _calculate_folds(groups: dict) -> dict:
    cfg = config()
    reserve = seal.sealed_ids(RESERVE)
    if not reserve:
        raise ValueError("Seal the internal reserve before building folds.")
    pool = training_pool()
    labels = {row["id"]: claim_label(row) for row in pool}
    out = {}
    for name in ("A", "B"):
        assignment = {int(k): v for k, v in groups[name]["assignment"].items()}
        straddling = {root for i, root in assignment.items() if i in reserve}
        excluded = sorted(i for i in labels if assignment[i] in straddling)
        kept = {i: assignment[i] for i in labels if i not in excluded}
        kept_labels = {i: labels[i] for i in kept}
        fold_of = folds.stratified_group_folds(kept, kept_labels, cfg["folds"], cfg["seed"])
        report = folds.balance_report(fold_of, kept_labels, kept, cfg["label_balance_tolerance"])
        result = {"protocol": name, "folds": cfg["folds"], "groups_digest": groups["digest"],
                  "threshold_status": groups["threshold_status"],
                  "final": bool(groups.get("confirmation")),
                  "reserve_groups_digest": seal.registry()[RESERVE]["groups_digest"],
                  "reserve_drawn_from_current_groups": seal.registry()[RESERVE]["groups_digest"] == groups["digest"],
                  "excluded_reserve_overlap": excluded, "fold_of": {str(i): f for i, f in sorted(fold_of.items())},
                  "balance": report}
        result["digest"] = fold_digest(result)
        out[name] = result
    return out


def _normalise(sentence: str) -> str:
    return re.sub(r"\s+", " ", sentence.casefold()).strip()


def seal_pubmed() -> dict:
    cfg = config()
    used = set()
    for path in PUBMED_USED:
        used |= {row["pmid"] for row in json_lines(local(path))}
    forbidden = set()
    for name in ("pubmed_dev", "pubmed_test"):
        for abstract in pubmed(local(EXPLORATORY[name])):
            forbidden |= {_normalise(s) for s in abstract.sentences}
    candidates, used_sentences = [], set()
    abstracts = list(pubmed(local(PUBMED_TRAIN_RAW)))
    for abstract in abstracts:
        if abstract.pmid in used:
            used_sentences |= {_normalise(s) for s in abstract.sentences}
    blocked = forbidden | used_sentences
    skipped = 0
    for abstract in abstracts:
        if abstract.pmid in used:
            continue
        if any(_normalise(s) in blocked for s in abstract.sentences):
            skipped += 1
            continue
        candidates.append(abstract.pmid)
    chosen = sorted(random.Random(cfg["seed"]).sample(sorted(candidates), cfg["pubmed_sealed_abstracts"]))
    return seal.register(PUBMED_SEAL, {
        "kind": "PubMed RCT training-file PMIDs never used by STANDARD or V2 (labels not stored here)",
        "ids": chosen, "count": len(chosen), "used_by_previous_versions": len(used),
        "excluded_for_sentence_overlap": skipped, "pool_after_filters": len(candidates),
        "overlap_rule": "exact normalised sentence match with any used abstract or with PubMed dev/test",
        "inputs": fingerprint([PUBMED_TRAIN_RAW, *PUBMED_USED, EXPLORATORY["pubmed_dev"],
                               EXPLORATORY["pubmed_test"]]),
    })


def create_audit_sheets() -> dict:
    """Freeze the three audit samples. Private sheets hold text; manifests hold identifiers only."""
    cfg = config()
    seed = cfg["seed"]
    rows = t1_all()
    by_id = {row["id"]: row for row in rows}
    documents = shared_corpus()
    created = {}
    pool = training_pool()  # raises unless the reserve is sealed; audits never show reserve claims
    if not contained("protocol", "audits", "grouping.json").exists():
        rows = pool
        similarity = _similarity(rows)
        lexical = set(grouping.claim_edges(rows, None, None)["lexical"])
        pairs = grouping.embedding_bins(rows, similarity, lexical, AUDIT_BINS, cfg["embedding_audit_pairs"] // 5,
                                        seed)
        items = [{"item_id": n} | p for n, p in enumerate(pairs)]
        private = [{"item_id": n, "cosine": p["cosine"], "left_claim": by_id[p["left"]]["claim"],
                    "right_claim": by_id[p["right"]]["claim"]} for n, p in enumerate(pairs)]
        created["grouping"] = audits.write_sheet("grouping", items, private, seed)
    if not contained("protocol", "audits", "hard_negatives.json").exists():
        statuses = supervision.sentence_statuses(pool, documents)
        unlabeled = audits.sample([s for s in statuses if s.status == "unlabeled"],
                                  cfg["hard_negative_audit"]["unmarked_cited"], seed)
        mined = audits.sample(supervision.mined_sentences(pool, documents, [])["sentences"],
                              cfg["hard_negative_audit"]["mined"], seed + 1)
        chosen = [(s, "unmarked_cited") for s in unlabeled] + [(s, "mined_unjudged") for s in mined]
        random.Random(seed).shuffle(chosen)
        items, private = [], []
        for n, (s, source) in enumerate(chosen):
            row = by_id[s.claim_id]
            gold = row["evidence"].get(str(s.doc), [])
            rationale = " | ".join(documents[s.doc]["abstract"][i] for item in gold for i in item["sentences"])
            items.append({"item_id": n, "claim_id": s.claim_id, "doc": s.doc, "index": s.index, "source": source})
            private.append({"item_id": n, "source": source, "claim": row["claim"],
                            "sentence": documents[s.doc]["abstract"][s.index],
                            "gold_rationale_same_abstract": rationale or "(none: other abstract)"})
        created["hard_negatives"] = audits.write_sheet("hard_negatives", items, private, seed)
    if not contained("protocol", "audits", "contradictions.json").exists():
        support = [row for row in pool if claim_label(row) == "SUPPORT"]
        random.Random(seed).shuffle(support)
        items, private = [], []
        for row in support:
            options = contradictions.candidates(row["claim"])
            if not options:
                continue
            rule, generated = options[random.Random(seed + row["id"]).randrange(len(options))]
            n = len(items)
            items.append({"item_id": n, "claim_id": row["id"], "rule": rule})
            private.append({"item_id": n, "rule": rule, "original_claim": row["claim"], "generated_claim": generated})
            if len(items) == cfg["contradiction_audit"]:
                break
        created["contradictions"] = audits.write_sheet("contradictions", items, private, seed)
    return {name: {"items": len(m["items"]), "status": m["status"]} for name, m in created.items()}


def dry_run() -> dict:
    """Exercise fold construction and supervision end to end without any model (CPU, numbers only)."""
    cfg = config()
    folds_a = read_json(contained("protocol", "folds_A.json"))
    fold_of = {int(k): v for k, v in folds_a["fold_of"].items()}
    pool = {row["id"]: row for row in training_pool()}
    reserve = seal.sealed_ids(RESERVE)
    documents = shared_corpus()
    assignment = _groups("A")
    labels = {i: claim_label(row) for i, row in pool.items()}
    report = []
    for f in range(cfg["folds"]):
        held = [pool[i] for i, g in fold_of.items() if g == f]
        train = [pool[i] for i, g in fold_of.items() if g != f]
        if {r["id"] for r in held} & {r["id"] for r in train} or ({r["id"] for r in held + train} & reserve):
            raise AssertionError("Fold leakage or reserve exposure.")
        fit, inner = supervision.inner_split(train, assignment, labels, 0.15, cfg["seed"] + f)
        statuses = supervision.sentence_statuses(fit, documents)
        mined = supervision.mined_sentences(fit, documents, held)
        probe = supervision.probes(fit, inner, documents, cfg["seed"] + f)
        report.append({
            "fold": f, "held_out_claims": len(held), "fit_claims": len(fit), "inner_claims": len(inner),
            "verifier_pairs_by_source": dict(Counter(p.source for p in supervision.verifier_pairs(
                fit, documents, augment=True, seed=cfg["seed"]))),
            "sentence_status_counts": dict(Counter(s.status for s in statuses)),
            "ranker_rows": {policy: len(supervision.ranker_rows(statuses + mined["sentences"], policy, cfg["seed"]))
                            for policy in supervision.RANKER_POLICIES},
            "mining": mined["counts"],
            "probe_pairs": {k: len(v) for k, v in probe.items()},
            "held_out_documents_in_fit_links": len(set().union(*(linked_documents(r) for r in held))
                                                   & set().union(*(linked_documents(r) for r in fit))),
        })
    return {"protocol": "A", "folds_digest": folds_a["digest"], "folds": report}


SUB_THRESHOLD_MIN_YES = 3


def confirm_grouping(ai_assisted: bool = False) -> dict:
    """Apply the pre-registered rule (DECISION_LOG D-017) to the completed grouping audit, then finalise folds.

    If at least SUB_THRESHOLD_MIN_YES decided pairs in a below-threshold bin are judged overlapping, the threshold
    is lowered to the lowest such bin's lower edge (more merging, never less) and groups and folds are rebuilt.
    """
    if ai_assisted:
        summary, protected = ai_review.validate()
        if config()["embedding_threshold"] != ai_review.THRESHOLD:
            raise ValueError("D-037 requires the configured threshold to remain 0.65.")
        confirmation = _ai_confirmation(summary)
        return _confirm(ai_review.THRESHOLD, "confirmed by D-037 AI-assisted audit", confirmation, protected)

    summary = audits.summarise("grouping")
    if not summary["complete"]:
        raise ValueError("The grouping audit has missing verdicts.")
    provenance_path = contained("protocol", "audits", "grouping_provenance.json")
    sheet = PRIVATE_AUDITS / "grouping.csv"
    if not provenance_path.exists() or read_json(provenance_path).get("official_sheet_sha256") != sha256(sheet):
        raise PermissionError("The grouping verdicts must come from a human reviewer through 'review-import' "
                              "(no provenance record for the current sheet).")
    provenance = read_json(provenance_path)
    existing_groups = read_json(contained("protocol", "groups.json"))
    threshold = existing_groups["threshold"]
    lowered = [float(name.split("-")[0]) for name, counts in summary["by_bin"].items()
               if float(name.split("-")[1]) <= threshold + 1e-9 and counts.get("yes", 0) >= SUB_THRESHOLD_MIN_YES]
    new = min([threshold, *lowered])
    status = ("confirmed by grouping audit" if new == threshold
              else f"confirmed by grouping audit (lowered from {threshold} to {new})")
    confirmation = {
        "rule": "D-017", "confirmed_at": datetime.now(UTC).isoformat(), "reviewer_id": provenance["reviewer_id"],
        "audit_sheet_sha256": sha256(sheet), "provenance_sha256": sha256(provenance_path),
        "by_bin": summary["by_bin"], "threshold_before": threshold, "threshold_after": new}
    existing = existing_groups.get("confirmation")
    if (existing and existing["rule"] == "D-017"
            and all(existing[key] == confirmation[key] for key in ("audit_sheet_sha256", "provenance_sha256"))):
        return _confirm(threshold, existing_groups["threshold_status"], existing, [])
    return _confirm(new, status, confirmation, [])


def _ai_confirmation(summary: dict) -> dict:
    return {"rule": ai_review.RULE, "audit": summary, "threshold_after": ai_review.THRESHOLD}


def _check_confirmation(groups: dict) -> None:
    confirmation = groups["confirmation"]
    if confirmation["rule"] == ai_review.RULE:
        summary, protected = ai_review.validate()
        if (confirmation != _ai_confirmation(summary)
                or groups["threshold"] != ai_review.THRESHOLD
                or config()["embedding_threshold"] != ai_review.THRESHOLD):
            raise ValueError("AI confirmation no longer matches the audit or the authorised threshold.")
        for name in ("A", "B"):
            assignment = groups[name]["assignment"]
            if any(assignment[str(left)] != assignment[str(right)] for left, right in protected):
                raise ValueError("A protected AI audit pair is split between groups.")
    elif confirmation["rule"] == "D-017":
        path = contained("protocol", "audits", "grouping_provenance.json")
        sheet = contained("audits", "private", "grouping.csv")
        provenance = read_json(path)
        if (sha256(path) != confirmation["provenance_sha256"]
                or sha256(sheet) != confirmation["audit_sheet_sha256"]
                or provenance.get("official_sheet_sha256") != confirmation["audit_sheet_sha256"]):
            raise ValueError("The human audit provenance changed after confirmation.")
    else:
        raise ValueError("Unknown grouping confirmation rule.")


def verify_folds(groups: dict | None = None, records: dict | None = None) -> dict:
    """Recompute integrity from assignments and verify both outer and inner splits."""
    groups = groups if groups is not None else read_json(contained("protocol", "groups.json"))
    records = records if records is not None else {
        name: read_json(contained("protocol", f"folds_{name}.json")) for name in ("A", "B")}
    if set(records) != {"A", "B"}:
        raise ValueError("Both Protocol A and B folds are required.")
    if (not groups.get("confirmation") or groups["digest"] != _group_digest(groups)
            or groups["inputs"] != fingerprint(list(T1_SCIFACT))):
        raise ValueError("Grouping confirmation, digest, or source inputs are invalid.")
    _check_confirmation(groups)
    pool = training_pool()
    labels = {row["id"]: claim_label(row) for row in pool}
    reserve_entry = seal.registry()[RESERVE]
    reserve = set(reserve_entry["ids"])
    if (reserve_entry["content_digest"] != digest({
            k: v for k, v in reserve_entry.items() if k not in {"sealed_at", "content_digest"}})
            or reserve_entry["count"] != len(reserve) or reserve_entry["inputs"] != groups["inputs"]):
        raise ValueError("The sealed reserve registry entry failed integrity validation.")
    cfg = config()
    out = {}
    a_to_b = {}
    for i, root_a in groups["A"]["assignment"].items():
        root_b = groups["B"]["assignment"][i]
        if a_to_b.setdefault(root_a, root_b) != root_b:
            raise ValueError("Protocol A groups must refine Protocol B groups.")
    for name, record in records.items():
        assignment = {int(k): v for k, v in groups[name]["assignment"].items()}
        if set(assignment) != set(labels) | reserve:
            raise ValueError(f"Protocol {name} groups do not cover the frozen pool and reserve.")
        excluded_roots = {assignment[i] for i in reserve}
        excluded = {i for i in labels if assignment[i] in excluded_roots}
        fold_of = {int(k): v for k, v in record["fold_of"].items()}
        if (not record["final"] or record["protocol"] != name or record["folds"] != cfg["folds"]
                or record["groups_digest"] != groups["digest"] or record["digest"] != fold_digest(record)
                or set(fold_of) != set(labels) - excluded or set(record["excluded_reserve_overlap"]) != excluded
                or set(fold_of.values()) != set(range(cfg["folds"]))):
            raise ValueError(f"Protocol {name} has a stale fold identity or incorrect pool membership.")
        balance = folds.balance_report(fold_of, {i: labels[i] for i in fold_of},
                                       {i: assignment[i] for i in fold_of}, cfg["label_balance_tolerance"])
        if record["balance"] != balance or not balance["group_integrity_pass"] or (
            name == "A" and not balance["label_balance_pass"]
        ):
            raise ValueError(f"Protocol {name} fails group integrity or its required label balance.")
        for fold in range(cfg["folds"]):
            by_id = {row["id"]: row for row in pool}
            held = [by_id[i] for i, f in sorted(fold_of.items()) if f == fold]
            train = [by_id[i] for i, f in sorted(fold_of.items()) if f != fold]
            fit, inner = supervision.inner_split(train, assignment, labels, 0.15, cfg["seed"] + fold)
            held_ids, fit_ids, inner_ids = [{row["id"] for row in part} for part in (held, fit, inner)]
            held_groups, fit_groups, inner_groups = [{assignment[i] for i in part}
                                                       for part in (held_ids, fit_ids, inner_ids)]
            if (fit_ids | inner_ids != {row["id"] for row in train}
                    or fit_ids & inner_ids or held_ids & (fit_ids | inner_ids)
                    or held_groups & (fit_groups | inner_groups) or fit_groups & inner_groups):
                raise ValueError(f"Protocol {name} fold {fold} crosses protected groups.")
        out[name] = {"digest": record["digest"], "claims": len(fold_of), "excluded_reserve_overlap": len(excluded),
                     "folds": cfg["folds"], "outer_and_inner_group_overlap": 0, "label_balance_pass":
                         balance["label_balance_pass"]}
    return out


def _confirm(threshold, status, confirmation, protected) -> dict:
    existing_path = contained("protocol", "groups.json")
    if existing_path.exists():
        existing = read_json(existing_path).get("confirmation")
        if existing and existing != confirmation:
            raise PermissionError("An existing grouping confirmation is frozen.")
    result = _calculate_groups(threshold, status, confirmation, protected)
    candidates = _calculate_folds(result["groups"])
    report = verify_folds(result["groups"], candidates)
    _publish_groups(result)
    for name, record in candidates.items():
        write_protocol(f"folds_{name}.json", record)
    return {"threshold": threshold, "status": status, "confirmation": confirmation, "folds": report,
            "components": {name: audit["components"] for name, audit in result["audit"].items()},
            "edge_counts": result["groups"]["edge_counts"]}
