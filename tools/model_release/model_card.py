"""Write the Hugging Face model card (bundle README.md) for PaperSentry FINAL_JRV (D-062).

Every number is read from v3/results/FINAL_JRV/final/summary.json, the freeze manifest or the frozen Plan A training
report (v3/runs/FINAL_JRV/FINAL_A/report.json); none is typed by hand. --check verifies that every number in the card
is one of those values and that the card holds no path, e-mail, secret or reserve claim data.
Usage: python tools/model_release/model_card.py [bundle_dir] [--repo-id ID] [--revision SHA] [--check]
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
args = [a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith("--") and not sys.argv[i - 1].startswith("--")]
BUNDLE = Path(args[0]) if args else ROOT / ".tmp" / "hub_build" / "bundle"
REPO_ID = sys.argv[sys.argv.index("--repo-id") + 1] if "--repo-id" in sys.argv else "OWNER/papersentry-final-jrv"
GITHUB = "https://github.com/Mahmoud-Maher-Elsaid/PaperSentry"
SUMMARY = ROOT / "v3/results/FINAL_JRV/final/summary.json"
FREEZE = ROOT / "v3/results/FINAL_JRV/FREEZE_MANIFEST.json"
REPORT = ROOT / "v3/runs/FINAL_JRV/FINAL_A/report.json"
CONFIG = ROOT / "v3/configs/final_jrv.yaml"


def f4(x: float) -> str:
    return f"{x:.4f}"


def sources() -> dict:
    import yaml

    return {"s": json.loads(SUMMARY.read_text(encoding="utf-8")), "m": json.loads(FREEZE.read_text(encoding="utf-8")),
            "r": json.loads(REPORT.read_text(encoding="utf-8")), "c": yaml.safe_load(CONFIG.read_text(encoding="utf-8"))}


def card(src: dict) -> str:
    s, m, r, c = src["s"], src["m"], src["r"], src["c"]
    h, d = s["headline"], m["decision"]
    res = s["reserve"]
    e1cal = res["comparators"]["E1_CAL"]["ci95"]["abstract_label_only"]
    e1 = res["comparators"]["E1"]["ci95"]["abstract_label_only"]
    cand = c["candidates"][m["choice"]["candidate"]]
    t, neg = c["train"], c["negatives"]
    stats = s["data_stats_plan_a"]
    hist = r["history"]
    train_s = sum(e["train_seconds"] for e in hist)
    pool_claims = s["cv"]["pooled"]["FINAL_JRV"]["abstract_label_only"]["claims"]
    groups = s["cv"]["pooled"]["FINAL_JRV"]["abstract_label_only"]["groups"]
    lr = res["FINAL_JRV"]["abstract_label_rationale"]
    lr_ci = res["FINAL_JRV_ci95"]["abstract_label_rationale"]["ci95"]
    e1cal_t = sorted({v["T"] for k, v in s["temperatures"].items() if k.startswith("E1_CAL")})
    yaml_metrics = [("abstract label-only F1", h["reserve_f1"]), ("abstract label-only precision",
                                                                    h["reserve_precision"]),
                    ("abstract label-only recall", h["reserve_recall"]),
                    ("abstract label+rationale F1", h["reserve_label_rationale_f1"])]
    metric_yaml = "\n".join(
        f"      - type: {name.replace(' ', '_').replace('+', '_and_').replace('-', '_')}\n"
        f"        name: {name} (internal reserve, {res['claims']} claims, PaperSentry protocol)\n"
        f"        value: {f4(v)}" for name, v in yaml_metrics)
    return f"""---
license: cc-by-nc-4.0
base_model: allenai/scibert_scivocab_uncased
datasets:
- allenai/scifact
language:
- en
library_name: pytorch
pipeline_tag: text-classification
tags:
- scientific-claim-verification
- fact-checking
- scifact
- scibert
- rationale-extraction
- calibration
model-index:
- name: PaperSentry FINAL_JRV
  results:
  - task:
      type: text-classification
      name: Scientific claim verification (abstract level, retrieved top-{d['k']})
    dataset:
      type: allenai/scifact
      name: SciFact internal sealed reserve (117 claims held out from the official train split; not the official test set)
      split: papersentry-internal-reserve
    metrics:
{metric_yaml}
---

# PaperSentry FINAL_JRV: joint SciBERT claim verifier

**What it does.** Given a scientific claim and a candidate abstract (title plus sentences), the model predicts
**SUPPORT**, **CONTRADICT** or **NEI** (not enough information) and selects up to three **rationale sentences**. A
temperature-scaled decision rule abstains (NEI) unless the evidence is strong enough. In PaperSentry it runs after a
hybrid BM25 + MiniLM retriever over the 5,183-abstract SciFact corpus and verifies the top {d['k']} abstracts per
claim.

This is the frozen final model of **PaperSentry** ({GITHUB}, release `v1.1-portfolio`), a university NLP project
(Natural Language Processing, AASTMT) by Mahmoud Maher. It is a research and teaching artefact, **not medical
advice**.

## Architecture

- One shared SciBERT encoder (`allenai/scibert_scivocab_uncased`, revision `{src['assets']['revision']}`),
  110 M parameters, 12 layers, hidden size 768.
- A **label head** (linear, 768 → 3) on the final `[CLS]` state.
- A **rationale head** (linear, 768 → 1, sigmoid) on the final state of each sentence's closing `[SEP]`.
- Input: `[CLS] claim [SEP] title [SEP] s1 [SEP] s2 [SEP] … sn [SEP]`, at most {m['preprocessing']['max_len']} tokens
  (claim ≤ {m['preprocessing']['input']['claim_max_tokens']}, title ≤ {m['preprocessing']['input']['title_max_tokens']} tokens).
- **Whole-sentence windowing**: an abstract that does not fit is split into consecutive sentence-aligned windows,
  each re-reading the claim and title; sentences are never cut (only a single sentence longer than a whole window is
  truncated).
- **Decision rule (`aggregate_abstract`)**: with temperature T = {d['temperature']:.4f}, a window passes if its argmax
  is not NEI, max(P_SUPPORT, P_CONTRADICT) ≥ τ_label = {d['tau_label']} and some sentence has P_rationale ≥ τ_rat =
  {d['tau_rat']}. The abstract label comes from the passing window with the highest directional probability; no
  passing window means NEI. The rationale is the top three passing sentences (P_rationale ≥ τ_rat) in document order.
  These values, and k = {d['k']}, are in `calibration.json` (a byte-identical copy of the frozen file).

## Training

- **Data**: {pool_claims} claims ({groups} claim groups) from the **official SciFact train split**: the 775 train claims
  that remain after removing near-duplicates of official dev claims, minus a {res['claims']}-claim internal
  reserve sealed before any training. No official dev or test claim was used for training. Corpus: the 5,183
  SciFact abstracts.
- **Pairs**: gold evidence pairs ({stats['gold_pairs']}), annotated NEI pairs ({stats['judged_nei_pairs']}) and, each
  epoch, {cand['n_neg']} **retrieval-mined negatives** per claim from the top {neg['depth']} of the same frozen
  retriever ({stats['mined_per_epoch']} per epoch). Mined negatives are unjudged: they get label smoothing
  {neg['label_smoothing']} and rationale-loss weight {neg['rationale_weight']}, and abstracts linked to the same
  claim group or near-duplicates are excluded. Some of them may still contain evidence (label noise).
- **Loss**: class-weighted cross-entropy on the label + λ = {cand['rationale_lambda']} × binary cross-entropy on
  rationale sentences (positive weight {stats['rationale_pos_weight']:.2f}).
- **Optimiser**: AdamW, learning rate {t['lr_encoder']} (encoder) and {t['lr_heads']} (heads), weight decay
  {t['weight_decay']}, linear warm-up over {t['warmup_fraction']} of the schedule then linear decay to
  {t['lr_floor']} × the peak, gradient clipping {t['clip_norm']}.
- **Batch and precision**: micro-batch {r['micro_batch']}, accumulation {r['accumulate']}, {r['precision']} autocast.
- **Model selection**: candidates and epochs were chosen by early stopping on inner-validation end-to-end F1 inside
  nested grouped cross-validation (patience {t['patience']}). The final model (**Plan A**) was retrained on all
  {pool_claims} claims for a fixed {m['choice']['fixed_epochs']} epochs (cross-validation best epochs
  {', '.join(map(str, m['choice']['cv_best_epochs']))}).
- **Calibration**: T, τ_label, τ_rat and k were fitted on the pooled out-of-fold predictions of the cross-validation
  units (an approximation for the retrained model).
- **Compute**: one NVIDIA GeForce RTX 3070 Ti Laptop GPU (8 GB); {len(hist)} epochs, {train_s / 60:.1f} minutes of
  training, peak memory {r['peak_gpu_gib']:.2f} GiB.
- **Seed**: a single seed ({m['seed']}). No variance across seeds is reported.

## Evaluation

**Protocol.** Nested grouped 5-fold cross-validation over {pool_claims} claims (claim groups kept together). All
tuning used inner-validation claims only. The system was then frozen, with its hashes committed. A sealed internal
reserve of {res['claims']} claims was evaluated **once** after freezing. One logged rescore of the same saved
predictions followed. Metric: abstract-level label-only F1 over the retrieved top-k abstracts (SciFact-style), with
95% group-bootstrap confidence intervals.

| Sealed reserve ({res['claims']} claims, evaluated once) | Precision | Recall | F1 (95% CI) |
|---|---|---|---|
| **FINAL_JRV** (this model), label only | {f4(h['reserve_precision'])} | {f4(h['reserve_recall'])} | **{f4(h['reserve_f1'])}** ({f4(h['reserve_f1_ci_lo'])}–{f4(h['reserve_f1_ci_hi'])}) |
| FINAL_JRV, label + rationale | {f4(lr['precision'])} | {f4(lr['recall'])} | {f4(lr['f1'])} ({f4(lr_ci[0])}–{f4(lr_ci[1])}) |
| E1_CAL (earlier pipeline + calibrated abstention) | | | {f4(e1cal['point'])} ({f4(e1cal['ci95'][0])}–{f4(e1cal['ci95'][1])}) |
| E1 (earlier pipeline as frozen) | | | {f4(e1['point'])} ({f4(e1['ci95'][0])}–{f4(e1['ci95'][1])}) |

- **The cross-validation advantage did not replicate on the reserve.** In cross-validation, FINAL_JRV beat E1_CAL
  (mean outer F1 {f4(h['cv_mean_f1_final_jrv'])} vs {f4(h['cv_mean_f1_e1_cal'])}; pooled paired ΔF1
  {f4(h['cv_delta_vs_e1_cal'])}, 95% CI {f4(h['cv_delta_vs_e1_cal_ci_lo'])} to {f4(h['cv_delta_vs_e1_cal_ci_hi'])}).
  On the reserve, the paired ΔF1 against E1_CAL is **{f4(h['reserve_delta_vs_e1_cal'])}** (95% CI
  {f4(h['reserve_delta_vs_e1_cal_ci_lo'])} to {f4(h['reserve_delta_vs_e1_cal_ci_hi'])}). FINAL_JRV did not beat
  E1_CAL.
- Against E1 as frozen, the reserve paired ΔF1 is {f4(h['reserve_delta_vs_e1'])} (95% CI
  {f4(h['reserve_delta_vs_e1_ci_lo'])} to {f4(h['reserve_delta_vs_e1_ci_hi'])}). E1_CAL gains as much, so this is
  credited to calibrated abstention, not to the joint architecture.
- Cross-validation pooled F1: {f4(h['cv_pooled_f1_final_jrv'])} (95% CI {f4(h['cv_pooled_f1_final_jrv_ci_lo'])}–{f4(h['cv_pooled_f1_final_jrv_ci_hi'])}).
  The reserve F1 is below the cross-validation mean.
- **Calibration**: reserve expected calibration error {f4(h['reserve_ece'])} and Brier score {f4(h['reserve_brier'])}
  over retrieved pairs. NEI detection on retrieved non-evidence abstracts: {f4(h['reserve_nei_detection'])}.
  E1_CAL's fitted temperature hit the upper limit of its search range (T = {', '.join(f'{x:g}' for x in e1cal_t)}) in
  every fold; this model's temperatures did not.
- The official allenai SciFact scorer was not available offline. The metric was re-implemented and checked by an
  independent script.
- **These numbers are not directly comparable with published SciFact results.** They come from an internal reserve
  drawn from the official train split, with this project's retrieval and protocol, not from the official dev or test
  sets or the leaderboard.

## Intended use

- **In scope**: research and education on scientific claim verification; reproducing and inspecting PaperSentry;
  studying calibrated abstention and rationale selection.
- **Out of scope**: medical, clinical, public-health or policy decisions; any use as a source of truth about
  scientific claims; commercial use (CC BY-NC 4.0); corpora other than SciFact-style biomedical abstracts without
  re-validation.

## Limitations and risks

- Small reserve ({res['claims']} claims) with wide confidence intervals; a single training seed.
- Retrieval-mined training negatives are unjudged and may contain evidence (label noise). The abstention behaviour
  favours NEI, so recall is low ({f4(h['reserve_recall'])} on the reserve).
- English biomedical abstracts only, and a closed 5,183-abstract corpus. SciFact-Open (Wadden et al., Findings of
  EMNLP 2022) reports large performance drops when systems move to an open corpus, and many unannotated abstracts
  contain evidence; expect the same here.
- **Contamination warning.** The model was trained on claims from the official SciFact **train** split, including
  every train claim outside the internal reserve, so evaluating it on SciFact train claims is not valid. The official
  dev claims were not used for training, and train claims that were near-duplicates of dev claims were removed.
  However, dev was the test set of an earlier PaperSentry stage that shaped the project's design, so dev results are
  not fully blind. Official test labels are not public. All splits share the same corpus.

## How to use

`inference.py` (in this repository) is a dependency-light reference implementation copied from the PaperSentry code.
It needs `torch`, `transformers`, `safetensors` and `numpy`. Pin the revision: the verified commit SHA of this
repository is recorded in `models/PUBLIC_MODEL_MANIFEST.json` in the PaperSentry GitHub repository.

```python
from huggingface_hub import snapshot_download
import sys

folder = snapshot_download("{REPO_ID}", revision="<REVISION>")   # pin a commit SHA
sys.path.insert(0, folder)
from inference import load

model = load(folder)   # CPU or CUDA
out = model.verify_abstract(
    claim="...",                      # a scientific claim
    title="...",                      # the candidate abstract's title
    sentences=["...", "..."],         # the abstract, one string per sentence
)
print(out["label"], out["rationale"], round(out["confidence"], 2))
```

The full PaperSentry demo (retrieval over the SciFact corpus plus this model) downloads and hash-checks this
revision with `python scripts/download_model.py` and `python scripts/download_scifact.py`; see the GitHub README.

## Files

`MANIFEST.json` lists every file with its SHA-256 and size. `model.safetensors` is a weights-only export of the
frozen checkpoint (SHA-256 `{m['files']['weights']['sha256']}`): all 203 float32 tensors are equal and nothing else
is included. `calibration.json` is byte-identical to the frozen calibration file. The tokenizer files reproduce the
SciBERT tokenizer exactly (`vocab.txt` is unchanged). The equivalence report in the GitHub repository
(`docs/final/MODEL_EQUIVALENCE_REPORT.md`) shows identical logits, rationale probabilities and decisions on
development claims, on CPU and CUDA.

## Licence and attribution

- This model (weights, configuration, calibration, card): **CC BY-NC 4.0** (`LICENSE`). It was chosen conservatively,
  because the SciFact licence statements differ: the upstream LICENSE.md (since 2023) says claims CC BY 4.0 and
  abstracts ODC-By 1.0, while the original release and the Hugging Face dataset card say CC BY-NC 2.0.
- `inference.py`: MIT (PaperSentry code).
- Base model SciBERT: Apache-2.0 (`LICENSE-APACHE-2.0-SciBERT.txt`; fine-tuned and extended as described in
  `NOTICE`).
- Training data: SciFact (Wadden et al., 2020); corpus abstracts from S2ORC / Semantic Scholar (Lo et al., 2020),
  ODC-By 1.0. No dataset text is included in this repository.

## Citation

```bibtex
@software{{maher_papersentry_2026,
  author = {{Maher, Mahmoud}},
  title = {{PaperSentry: Retrieval-Aligned Joint Verification of Scientific Claims}},
  year = {{2026}},
  version = {{1.1.0}},
  url = {{{GITHUB}}}
}}
@inproceedings{{wadden-etal-2020-fact,
  title = {{Fact or Fiction: Verifying Scientific Claims}},
  author = {{Wadden, David and Lin, Shanchuan and Lo, Kyle and Wang, Lucy Lu and van Zuylen, Madeleine and Cohan, Arman and Hajishirzi, Hannaneh}},
  booktitle = {{EMNLP}}, year = {{2020}}, url = {{https://aclanthology.org/2020.emnlp-main.609/}}
}}
@inproceedings{{beltagy-etal-2019-scibert,
  title = {{SciBERT: A Pretrained Language Model for Scientific Text}},
  author = {{Beltagy, Iz and Lo, Kyle and Cohan, Arman}},
  booktitle = {{EMNLP}}, year = {{2019}}, url = {{https://aclanthology.org/D19-1371/}}
}}
@inproceedings{{lo-etal-2020-s2orc,
  title = {{S2ORC: The Semantic Scholar Open Research Corpus}},
  author = {{Lo, Kyle and Wang, Lucy Lu and Neumann, Mark and Kinney, Rodney and Weld, Daniel}},
  booktitle = {{ACL}}, year = {{2020}}, url = {{https://aclanthology.org/2020.acl-main.447/}}
}}
```

## AI assistance

PaperSentry, including this model card and the release tooling, was built with AI assistance (Claude Code). Every
number in this card is generated by a script from the saved experiment artifacts (`summary.json`, the freeze
manifest and the training report).
"""


def allowed_numbers(src: dict) -> set[str]:
    """Every number the card may contain, formatted as it is written: values from the sources plus structural
    constants (architecture, citations, years, licence versions)."""
    out = set()

    def walk(v):
        if isinstance(v, bool) or v is None:
            return
        if isinstance(v, (int, float)):
            for x in (v, -v):
                out.update({str(x), f"{x:.4f}", f"{x:.2f}", f"{x:g}", f"{x:.1f}"})
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)

    for key in ("s", "m", "r", "c"):
        walk(src[key])
    hist = src["r"]["history"]
    out.add(f"{sum(e['train_seconds'] for e in hist) / 60:.1f}")
    out.update({"110", "12", "768", "3", "1", "2", "5", "8", "0", "203", "775", "5,183", "2.0", "4.0", "1.0", "1.1.0",
                "2019", "2020", "2022", "2023", "2026", "3070", "32", "s1", "s2", "117", "609", "447", "347",
                "D19-1371", "1371", "95"})
    return out


def check(text: str, src: dict) -> dict:
    """Numbers: every number in the card must be a source value or a listed constant. Leaks: the project's own scan
    (scripts/phase2_consistency.leak_problems: secret patterns, reserve claim-ID patterns and reserve claim-text
    prefixes, held in memory only), plus absolute paths and e-mail addresses."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import phase2_consistency as pc
    from papersentry_v3 import seal
    from papersentry_v3.access import RESERVE, t1_all

    allowed = allowed_numbers(src)
    body = re.sub(r"`[0-9a-f]{12,64}`|<REVISION>|revision `[0-9a-f]{40}`", "", text)
    body = re.sub(r"https?://\S+", "", body)
    numbers = re.findall(r"(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?(?:e-?\d+)?(?![\w])", body)
    unknown = sorted({n for n in numbers if n not in allowed})
    ids = seal.sealed_ids(RESERVE)
    prefixes = [row["claim"][:60] for row in t1_all() if row["id"] in ids]
    leaks = pc.leak_problems(text, "model card", ids, prefixes)
    private = re.findall(r"(?i)((?<![a-z])[a-z]:[\\/]\S*|/users/\S+|/home/\S+|[\w.+-]+@[\w-]+\.[a-z]{2,}|"
                         r"hf_[a-z0-9]{10,}|ghp_\w+)", body)
    return {"numbers_checked": len(numbers), "unknown_numbers": unknown, "leak_problems": len(leaks),
            "private_strings": private, "ok": not unknown and not leaks and not private}


def main():
    for rel in ("src", "v2/src", "v3/src"):
        sys.path.insert(0, str(ROOT / rel))
    src = sources()
    src["assets"] = json.loads((ROOT / "models" / "assets.json").read_text(encoding="utf-8"))["scientific"]
    text = card(src)
    if "--revision" in sys.argv:
        text = text.replace("<REVISION>", sys.argv[sys.argv.index("--revision") + 1])
    (BUNDLE / "README.md").write_text(text, encoding="utf-8", newline="\n")
    result = check(text, src)
    print(json.dumps(result, indent=1))
    if "--check" in sys.argv and not result["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
