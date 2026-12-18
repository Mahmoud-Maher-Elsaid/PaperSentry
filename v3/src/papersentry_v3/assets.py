"""R0 asset registry and licence ledger. Nothing here downloads; it verifies what the operator placed locally."""

from datetime import UTC, datetime

from papersentry.utils.paths import local, read_json, sha256
from papersentry_v3.paths import contained, write_protocol

# Licence status: verified (operator read the licence file), reported (stated by the authors or a model card,
# file not yet archived), discrepancy (sources disagree), unverified (unknown). Only verified/reported are usable,
# and "discrepancy" is usable solely under its conservative rules.
LICENCES = {
    "scifact": {"kind": "dataset", "licence": "CC BY-NC 2.0", "status": "reported",
                "source": "allenai/scifact repository README", "use": "non-commercial academic research only"},
    "scifact-open": {"kind": "dataset", "licence": "unknown", "status": "unverified",
                     "source": "github.com/dwadden/scifact-open (licence file not yet read)",
                     "use": "blocked until verified"},
    "healthver": {"kind": "dataset", "licence": "CC BY 4.0 (upstream repo) vs CC BY-NC 2.0 (Hugging Face mirror)",
                  "status": "discrepancy",
                  "source": "upstream sarrouti/healthver statement (per user review) and "
                            "huggingface.co/datasets/dwadden/healthver_entailment metadata",
                  "use": "conservative rules: treat as CC BY-NC 2.0; evaluation only, no training, no redistribution "
                         "of data or derived per-example outputs; attribution; keep under v3/data (git-ignored)"},
    "check-covid": {"kind": "dataset", "licence": "MIT", "status": "reported",
                    "source": "authors' statement (ACL Findings 2023 paper and repository)", "use": "evaluation only"},
    "covid-fact": {"kind": "dataset", "licence": "unknown", "status": "unverified", "source": "", "use": "excluded"},
    "climate-fever": {"kind": "dataset", "licence": "unknown", "status": "unverified", "source": "",
                      "use": "excluded"},
    "csabstruct": {"kind": "dataset", "licence": "unknown", "status": "unverified", "source": "", "use": "excluded"},
    "pubmed-rct": {"kind": "dataset", "licence": "unknown", "status": "unverified",
                   "source": "Dernoncourt and Lee (2017) repository; already used by STANDARD",
                   "use": "operator to confirm before V3 PubMed experiments"},
    "scibert": {"kind": "model", "licence": "Apache-2.0 (expected)", "status": "unverified",
                "source": "allenai/scibert_scivocab_uncased model card", "use": "operator to confirm"},
    "minilm": {"kind": "model", "licence": "Apache-2.0 (expected)", "status": "unverified",
               "source": "sentence-transformers/all-MiniLM-L6-v2 model card", "use": "operator to confirm"},
    "pubmedbert": {"kind": "model", "licence": "MIT", "status": "reported",
                   "source": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract model card", "use": "E9"},
    "deberta-v3-base": {"kind": "model", "licence": "MIT (expected)", "status": "unverified",
                        "source": "microsoft/deberta-v3-base model card", "use": "E10"},
    "specter2": {"kind": "model", "licence": "Apache-2.0 (expected)", "status": "unverified",
                 "source": "allenai/specter2_base model card", "use": "E12"},
    "medcpt": {"kind": "model", "licence": "unknown", "status": "unverified",
               "source": "ncbi/MedCPT model cards", "use": "E12"},
    "scifact-evaluator": {"kind": "code", "licence": "unknown", "status": "unverified",
                          "source": "allenai scifact evaluation script", "use": "scorer cross-check only"},
}

# Assets expected on disk. STANDARD models are verified against models/assets.json; new ones must be downloaded
# by the operator into v3/.cache/hf (HF_HOME) or v3/data/external and then hashed here.
LOCAL = {
    "scibert": ("standard", "scientific"),
    "minilm": ("standard", "dense"),
    "pubmedbert": ("v3", "v3/.cache/hf/hub/models--microsoft--BiomedNLP-BiomedBERT-base-uncased-abstract"),
    "deberta-v3-base": ("v3", "v3/.cache/hf/hub/models--microsoft--deberta-v3-base"),
    "specter2": ("v3", "v3/.cache/hf/hub/models--allenai--specter2_base"),
    "medcpt": ("v3", "v3/.cache/hf/hub/models--ncbi--MedCPT-Query-Encoder"),
    "scifact-open": ("v3", "v3/data/external/scifact_open"),
    "scifact-evaluator": ("v3", "v3/data/external/scifact_evaluator"),
    "healthver": ("v3", "v3/data/external/healthver"),
    "check-covid": ("v3", "v3/data/external/check_covid"),
}


def ledger() -> dict:
    path = contained("protocol", "licences.json")
    return read_json(path) if path.exists() else LICENCES


def write_ledger() -> dict:
    path = contained("protocol", "licences.json")
    if not path.exists():
        write_protocol("licences.json", LICENCES)
    return ledger()


def set_licence(name: str, status: str, source: str, licence: str | None = None) -> dict:
    if status not in ("verified", "reported", "discrepancy", "unverified"):
        raise ValueError("Unknown licence status.")
    current = ledger()
    entry = current[name] | {"status": status, "source": source, "updated": datetime.now(UTC).isoformat()}
    if licence:
        entry["licence"] = licence
    current[name] = entry
    write_protocol("licences.json", current)
    return entry


def usable(name: str) -> bool:
    return ledger()[name]["status"] in ("verified", "reported", "discrepancy")


EVALUATION_ONLY = ("healthver", "check-covid")


def training_allowed(name: str) -> bool:
    """Datasets under a licence discrepancy or evaluation-only terms may never supervise or select a model."""
    return usable(name) and name not in EVALUATION_ONLY and ledger()[name]["status"] != "discrepancy"


def verify() -> dict:
    standard = read_json(local("models", "assets.json"))
    out = {}
    for name, (origin, ref) in LOCAL.items():
        if origin == "standard":
            asset = standard[ref]
            mismatched = [f for f, digest in asset["files"].items() if sha256(local(asset["path"], f)) != digest]
            out[name] = {"status": "present-verified" if not mismatched else "hash-mismatch",
                         "revision": asset["revision"], "repository": asset["repository"]}
        else:
            path = local(ref)
            if not path.exists():
                out[name] = {"status": "absent", "expected_path": ref}
                continue
            files = {p.relative_to(path).as_posix(): sha256(p) for p in sorted(path.rglob("*")) if p.is_file()}
            out[name] = {"status": "present-hashed", "expected_path": ref, "files": files}
    write_protocol("assets.json", {"checked": datetime.now(UTC).isoformat(), "assets": out})
    return out
