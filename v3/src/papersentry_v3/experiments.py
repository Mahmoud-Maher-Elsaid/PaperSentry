"""Frozen experiment registry (EXPERIMENT_MATRIX Tier 1). Each experiment changes exactly the components named.

Hyperparameters in BASE are V2 followup-01's values, so that E1 (B0) reproduces the V2 recipe under the V3
protocol. They already satisfy the R6 requirements: a 100-epoch ceiling, patience 5, min_delta 0.001, AdamW with
decoupled weight decay 0.02 (BERT fine-tuning range 0.01-0.1; biases and LayerNorm excluded), dropout 0.2,
gradient clipping at norm 1.0, half-epoch linear warmup, then cosine decay to 10% over 12 epochs (held at 10%
afterwards). 100 epochs is a ceiling: early stopping ends every V2 SciFact run within 10 epochs.
"""

import copy

from papersentry_v3.paths import digest

BASE = {
    "max_epochs": 100, "patience": 5, "min_delta": 0.001, "batch": 12, "accumulate": 2, "max_length": 192,
    "dropout": 0.2, "weight_decay": 0.02, "clip_norm": 1.0, "learning_rate": 1.8e-05, "warmup_epochs": 0.5,
    "cosine_epochs": 12, "lr_floor": 0.1,
}

# Component options (each is a pre-registered, named recipe; see DECISION_LOG D-030..D-033).
VERIFIER_NEI = ("v2", "retrieval_realistic")       # E2 / RC1
VERIFIER_LOSS = ("sqrt_balanced", "inverse_balanced")  # E3 / RC2
SELECTION = ("macro_f1", "nll", "recall_at_3")    # E3 / RC4 (verifier), E5 / RC3 (ranker)
RANKER_POLICY = ("v2_reference", "exclude_unlabeled")  # E5 / RC3

B0 = {
    "verifier": {"nei": "v2", "loss": "sqrt_balanced", "selection": "macro_f1", "verified_contradictions": False},
    "ranker": {"policy": "v2_reference", "selection": "macro_f1"},
}

EXPERIMENTS = {
    "E1": {"title": "B0 reference: V2 recipe under the V3 protocol", "changes": {}, "train": ("verifier", "ranker"),
           "reuse": {}, "root_cause": None},
    "E2": {"title": "M1 retrieval-realistic NEI supervision", "changes": {"verifier": {"nei": "retrieval_realistic"}},
           "train": ("verifier",), "reuse": {"ranker": "E1"}, "root_cause": "RC1"},
    "E3": {"title": "M2 class-aware loss + NLL-aware selection",
           "changes": {"verifier": {"loss": "inverse_balanced", "selection": "nll"}},
           "train": ("verifier",), "reuse": {"ranker": "E1"}, "root_cause": "RC2, RC4"},
    "E4": {"title": "M3 manually verified contradiction pairs", "changes": {"verifier": {"verified_contradictions": True}},
           "train": ("verifier",), "reuse": {"ranker": "E1"}, "root_cause": "RC2"},
    "E5": {"title": "M5 ranker: unlabelled sentences excluded + recall@3 selection",
           "changes": {"ranker": {"policy": "exclude_unlabeled", "selection": "recall_at_3"}},
           "train": ("ranker",), "reuse": {"verifier": "E1"}, "root_cause": "RC3"},
}

PIPELINE = {
    "retrieval": "hybrid",            # BM25 + MiniLM, reciprocal rank fusion (STANDARD), frozen
    "documents": 3,                   # abstracts verified per claim (SciFact baseline convention)
    "rerank_pool": 20,                # pool for the old reranker ablation arm (D-016)
    "rationale_k": 3,                 # sentences considered per abstract (SciFact MAX_ABSTRACT_SENTS)
    "rationale_threshold": 0.5,       # ranker probability for a sentence to be a predicted rationale
}


def resolve(name: str, overrides: dict | None = None) -> dict:
    """Full configuration of an experiment: B0 components with its changes applied."""
    if name not in EXPERIMENTS:
        raise KeyError(f"Unknown experiment {name}; known: {sorted(EXPERIMENTS)}")
    spec = EXPERIMENTS[name]
    components = copy.deepcopy(B0)
    for component, change in {**spec["changes"], **(overrides or {})}.items():
        unknown = set(change) - set(components[component])
        if unknown:
            raise KeyError(f"Unknown {component} option(s): {sorted(unknown)}")
        components[component].update(change)
    _validate(components)
    cfg = {"experiment": name, "title": spec["title"], "hyperparameters": dict(BASE), "components": components,
           "train": list(spec["train"]), "reuse": dict(spec["reuse"]), "pipeline": dict(PIPELINE)}
    cfg["digest"] = digest({k: cfg[k] for k in ("hyperparameters", "components", "train", "reuse", "pipeline")})
    return cfg


def component_digest(cfg: dict, component: str) -> str:
    """Identity of one trained component; a reused component must match the source experiment's digest."""
    return digest({"hyperparameters": cfg["hyperparameters"], component: cfg["components"][component]})


def _validate(components: dict) -> None:
    v, r = components["verifier"], components["ranker"]
    if v["nei"] not in VERIFIER_NEI or v["loss"] not in VERIFIER_LOSS:
        raise ValueError("Unknown verifier option.")
    if v["selection"] not in ("macro_f1", "nll") or r["selection"] not in ("macro_f1", "recall_at_3"):
        raise ValueError("Unknown selection rule.")
    if r["policy"] not in RANKER_POLICY:
        raise ValueError("Unknown ranker policy.")
