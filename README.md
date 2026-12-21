# PaperSentry: Retrieval-Aligned Joint Verification of Scientific Claims

**Mahmoud Maher** · Registration no. 231000814 · Natural Language Processing

PaperSentry checks a scientific claim against a closed corpus of 5,183 PubMed abstracts (SciFact). It retrieves candidate abstracts, decides for each whether it **supports** or **contradicts** the claim or gives **not enough information** (NEI), and highlights the rationale sentences. The final system, **FINAL_JRV**, is one SciBERT model with a label head and a rationale head. It is trained on sentence-aligned windows of whole abstracts, with negatives mined by the same retriever used at inference, and followed by calibrated abstention.

<!-- FINAL_JRV:BEGIN (generated from v3/results/FINAL_JRV/final/summary.json) -->
<!-- run_id: 551eab8ed5566b58 -->

## Final results

**Confirmatory: sealed internal reserve** (117 claims, single access). Frozen FINAL_JRV (candidate C1, Tier 1, Plan A), end-to-end abstract label-only:

| System | Precision | Recall | F1 | F1 95% CI |
|---|---|---|---|---|
| FINAL_JRV (frozen) | 0.5088 | 0.3580 | 0.4203 | 0.3053–0.5390 |
| E1_CAL (pre-declared comparator) | 0.4935 | 0.4691 | 0.4810 | 0.3708–0.5833 |
| E1 (pre-declared comparator) | 0.1683 | 0.6543 | 0.2677 | 0.2071–0.3272 |

On the reserve, FINAL_JRV minus E1_CAL is -0.0607 F1 (paired 95% CI -0.1652 to 0.0439); the comparators were declared in the freeze manifest and scored in the same single pass. **FINAL_JRV's cross-validation advantage over E1_CAL did not replicate on the reserve.** Against E1 as frozen, the paired ΔF1 is 0.1526 on the reserve (95% CI 0.0443 to 0.2677) and 0.2482 in CV (CI 0.2048 to 0.2891); both intervals exclude zero. E1_CAL, which adds calibrated abstention to the same E1 models, scored at least as high on the reserve, so this gain over E1 is not attributed to the FINAL_JRV architecture.

**Development evidence: nested grouped 5-fold CV** (outer folds, seed 231000814; used for model selection, so some optimism is expected):

| System | Mean outer F1 | Pooled F1 | Pooled 95% CI |
|---|---|---|---|
| FINAL_JRV | 0.4804 | 0.4812 | 0.4329–0.5257 |
| E1_CAL | 0.4307 | 0.4317 | 0.3818–0.4783 |
| E1 | 0.2329 | 0.2330 | 0.2082–0.2576 |

Gates: G1 passed, G2 passed (CV ΔF1 vs E1_CAL 0.0496, 95% CI 0.0052 to 0.0925). Every number above was recomputed by an independent script (315/315 checks MATCH). Single training seed. Official allenai scorer: not available offline.
<!-- FINAL_JRV:END -->

## Architecture

![FINAL_JRV architecture](v3/results/FINAL_JRV/final/figures/architecture.png)

1. **Retrieval:** a frozen, label-free hybrid of BM25 and off-the-shelf MiniLM, fused by reciprocal rank fusion.
2. **Joint verifier:** SciBERT reads `[CLS] claim [SEP] title [SEP] s1 [SEP] …`. A label head on [CLS] predicts NEI / SUPPORT / CONTRADICT, and a rationale head on each sentence's [SEP] scores the evidence sentences.
3. **Decision:** `aggregate_abstract` with temperature T = 1.1161, k = 3, τ_label = 0.34 and τ_rat = 0.3.

Details are in [docs/final/ARCHITECTURE.md](docs/final/ARCHITECTURE.md) and the [report](PaperSentry_Final_Report.pdf). [docs/CODE_MAP.md](docs/CODE_MAP.md) shows which code the final system uses from each earlier project generation, and explains the project's terms (E1, E1_CAL, FINAL_JRV, C0/C1/C2, Plan A, G1/G2, D-numbers).

## Agentic evidence auditing (STANDARD stage)

PaperSentry includes a bounded, tool-using agentic auditor (`src/papersentry/agents/workflow.py`). After each round of retrieve → rerank → verify it decides by itself whether to stop or plan a follow-up round: a keyword query, an alternate retrieval policy, or a counter-evidence query (null or contrary findings after a provisional SUPPORT, replication after a CONTRADICT). It abstains (NEI) below a validation-tuned confidence threshold, stops early on opposing confident signals, and records a full action trace. The executed [agentic supplementary notebook](notebooks/PaperSentry_Agentic_Supplement.ipynb) runs it live with the existing STANDARD models, whose traces reproduce the saved ones, and reports the saved evaluation. That evaluation uses the 300-claim STANDARD test set (SciFact official dev), so it is not comparable with FINAL_JRV:

| Condition | Claim macro F1 | Abstracts assessed (mean) |
|---|---|---|
| Single pass | 0.4956 | 5.00 |
| Budget-matched single pass | 0.4932 | 12.00 |
| Agent (up to 3 rounds) | 0.5022 | 11.90 |

Agent − single pass: Δ 0.0066 (paired 95% CI -0.0072 to 0.0237). Agent − budget-matched single pass: Δ 0.0090 (paired 95% CI -0.0028 to 0.0255). Both intervals include zero, so **no performance improvement from the agent is claimed**. Its demonstrated value is auditability: counter-evidence search, cited sources, stop reasons and abstention. The agent was evaluated with the STANDARD models, not with FINAL_JRV.

## PubMed 200k RCT sentence classification (separate task)

This is a different task from claim verification: each sentence of an RCT abstract is classified by rhetorical role (BACKGROUND, OBJECTIVE, METHODS, RESULTS, CONCLUSIONS). Its numbers are not comparable with claim-verification F1. The best model, **SciBERT with context**, reached **accuracy 0.9148** and **macro F1 0.8626** on 29,493 test sentences. Context against target-only SciBERT gives Δ macro F1 0.0517 (paired 95% CI 0.0469 to 0.0564). The PubMed models were trained on a fixed 2,500-abstract subset of the training split, which is 1.3% of its 190,654 training abstracts (`configs/profiles.json:3`, applied in `src/papersentry/data/prepare.py:197`), and evaluated on the full test split of 29,493 sentences. Published results trained on the full split are therefore not directly comparable.

Source: `v3/results/FINAL_JRV/final/summary.json` (`context.standard_pubmed`), which records these numbers from the STANDARD results file `artifacts/metrics/standard/results.json` (local only, not in git). They are also shown in Section 22 of the final notebook and Section 9 of the agentic supplement.

## Interactive Evidence Voyage

[PaperSentry_Interactive_Evidence_Voyage.html](PaperSentry_Interactive_Evidence_Voyage.html) is one offline HTML file (about 2.5 MB; no network access, enforced by a content security policy) for presenting and discussing the project. It has three modes:
* **Voyage:** 20 stations from the question to the findings, each with interactive demos, the mathematics, the design reasons and the code location.
* **Explorer:** a zoomable architecture map with real tensor shapes, and a walkthrough of one claim.
* **Report:** a printable linear version.

Every number marked **R** (RECORDED) is read from a hash-registered artifact; hover it to see the file and SHA-256. Worked examples and illustrations are labelled as such. The threshold demo re-applies the decision rule to the saved outer-fold scores and reproduces the recorded CV F1 exactly. The builder and verifier are in `tools/voyage/`; screenshots are in `docs/final/voyage_screenshots/`. The Phase 3 audit is [docs/final/COMPREHENSIVE_FINAL_AUDIT.md](docs/final/COMPREHENSIVE_FINAL_AUDIT.md).

## Repository structure

| Path | Contents |
|---|---|
| `run_final.ps1` | single entry point (`-Stage`, `-Status`, `-Stop`, `-Resume`) |
| `v3/src/final_jrv/` | FINAL_JRV package: data and windows, negatives, model, losses, training, calibration, decision rule, evaluation, freeze, reserve evaluation, collection, pipeline, explanations |
| `v3/configs/final_jrv.yaml` | frozen configuration |
| `v3/results/FINAL_JRV/` | results: `final/summary.json` and figures, `phase2/` verification and ledger reports, `reserve/` metrics and the hash-recorded predictions record, `E1_CAL/VALIDITY.md` |
| `notebooks/PaperSentry_Final.ipynb` / `.html` | executed research notebook (with outputs) |
| `notebooks/PaperSentry_Agentic_Supplement.ipynb` / `.html` | executed agentic-auditor notebook (STANDARD agent and models, saved evaluation, PubMed results) |
| `PaperSentry_Final_Report.pdf` | final report (copy in `docs/final/`) |
| `demo/pages/1_FINAL_JRV.py` | Streamlit demo of the frozen system |
| `PaperSentry_Interactive_Evidence_Voyage.html` | offline interactive explanation (copy in `docs/final/`); built by `tools/voyage/` |
| `scripts/` | notebook and report builders, independent verification, consistency check, ledger, demo checks |
| `docs/final/` | architecture, dataset provenance, licence correction, reproducibility, limitations, testing report, submission checklist, repository state, public release fixes |
| `docs/CODE_MAP.md` | which modules the final system imports from earlier generations; glossary |
| `archive/` | superseded material (the early, never-executed research notebook) |
| `LICENSE`, `THIRD_PARTY_NOTICES.md`, `CITATION.cff` | MIT licence for the project's code; third-party licences; how to cite |
| `v3/DECISION_LOG.md` | every protocol decision (D-001 onward; FINAL_JRV D-039 to D-048; Phase 3 D-053 onward) |

Not in git: datasets, model weights and checkpoints (`v3/runs/`), caches, `.venv`. See [What runs from a fresh clone](#what-runs-from-a-fresh-clone).

## Run the demo from a fresh clone

The frozen FINAL_JRV model is published on the Hugging Face Hub: **[Mahmoud-Maher1210/papersentry-final-jrv](https://huggingface.co/Mahmoud-Maher1210/papersentry-final-jrv)**, pinned to revision `9e66e9d6b9fbc29817b722af068674106453ae56` ([model card](https://huggingface.co/Mahmoud-Maher1210/papersentry-final-jrv/blob/9e66e9d6b9fbc29817b722af068674106453ae56/README.md)). It is a weights-only export of the frozen checkpoint, proven tensor-identical, with identical logits and decisions ([MODEL_EQUIVALENCE_REPORT.md](docs/final/MODEL_EQUIVALENCE_REPORT.md)). **Model licence: CC BY-NC 4.0** (non-commercial; base model SciBERT Apache-2.0; see [MODEL_RELEASE_RIGHTS.md](docs/final/MODEL_RELEASE_RIGHTS.md)).

```powershell
git clone https://github.com/Mahmoud-Maher-Elsaid/PaperSentry
cd PaperSentry
.\scripts\setup.ps1                                 # creates .venv and installs requirements
.\.venv\Scripts\python.exe scripts\download_model.py     # model from the Hub + MiniLM retriever
.\.venv\Scripts\python.exe scripts\download_scifact.py   # official SciFact corpus
.\.venv\Scripts\python.exe -m streamlit run demo\pages\1_FINAL_JRV.py
```

* The downloads total about 535 MB. Every file is checked against the SHA-256 in [models/PUBLIC_MODEL_MANIFEST.json](models/PUBLIC_MODEL_MANIFEST.json); a file that fails is deleted and refused. No token is needed. The files go to git-ignored folders (`models/final_jrv/`, `models/all-MiniLM-L6-v2/`, `.cache/public/`).
* The model comes from the Hub at the pinned revision. The retriever is the off-the-shelf `sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243fdf4`, from its original repository. The SciFact corpus comes from the official release, and its archive must match the project's own copy byte for byte. Nothing from the datasets is republished.
* The BM25 and dense indexes are rebuilt locally on first use (22 s with a GPU in the fresh-clone test; longer on CPU). On 50 development claims, the rebuilt retrieval returns exactly the frozen top-20 pools.
* Instead of the two commands, the demo page also offers a **Download model and data** button. The page shows which mode it runs in: local frozen files, or the verified public bundle with its revision.
* Same decision code: the public mode reuses `final_jrv.pipeline.Pipeline` (only file locations differ), so labels, rationales and confidences equal the frozen system's. The tests in `tests/test_public_bundle.py` check this.

## What runs from a fresh clone

The repository publishes the code, the executed notebooks, the PDF report, the voyage and every aggregate result. The frozen model is published separately on the Hugging Face Hub (above), and the demo runs from a fresh clone after the verified download. The repository does **not** publish the datasets, the original checkpoint file or the run folders. Without them, the following cannot run:

| Component | Needs (not in git) |
|---|---|
| Streamlit demo in **local frozen mode** | `v3/runs/FINAL_JRV/FINAL_A/best.pt` and `v3/runs/FINAL_JRV/FINAL_A/calib.json` (SHA-256 in `v3/results/FINAL_JRV/FREEZE_MANIFEST.json`), the SciBERT and MiniLM snapshots, and the corpus in `data/`. **Not needed for the public mode**: after `scripts/download_model.py` and `scripts/download_scifact.py`, the demo runs the same frozen model |
| Re-executing `notebooks/PaperSentry_Final.ipynb` | `data/processed/`, `models/assets.json`, the CV run folders under `v3/runs/FINAL_JRV/` (curves, out-of-fold predictions) and the files above |
| Re-executing `notebooks/PaperSentry_Agentic_Supplement.ipynb` | the STANDARD-stage models and metrics in `artifacts/` (about 13 GB) |
| Data-dependent tests | `data/`, `models/assets.json`, `v2/runs/`. In a fresh clone the V3 tests that need them are skipped with the reason `requires local data: <path>`. Two V2 tests that need `data/processed/standard/` still fail with `FileNotFoundError`, because `v2/` is a frozen, fingerprinted tree and is not edited |
| Rebuilding and verifying the voyage (`tools/voyage/`) | `artifacts/metrics/standard/results.json`. Its source-hash check also expects LF line endings, as stored in git (on Windows, clone with `git -c core.autocrlf=false clone …`) |

**Why they are not published.** The checkpoint and run folders are too large for git (`v3/runs/` is about 18 GB, `artifacts/` about 13 GB), and they are derived from the datasets, whose raw files PaperSentry does not redistribute (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). The datasets can be obtained from their sources; checksums are in [docs/final/DATASET_PROVENANCE.md](docs/final/DATASET_PROVENANCE.md). Retraining is locked after the confirmatory run (D-047), so a new checkpoint would not be the frozen system.

**What you can inspect without them:**
* all source code, configurations and protocol records;
* the executed notebooks with their outputs (`notebooks/*.ipynb` and the HTML exports);
* the [PDF report](PaperSentry_Final_Report.pdf) and the offline [Interactive Evidence Voyage](PaperSentry_Interactive_Evidence_Voyage.html);
* the aggregate results (`v3/results/FINAL_JRV/final/summary.json`, `reserve/metrics.json`, `reserve/confusion.csv`, figures);
* the Streamlit page itself: before the download, it opens, shows the verified results and offers the verified download;
* the tests: in a fresh clone the root suite passes 33 and skips 1 (the public-bundle reproduction test, which runs once the model and corpus are downloaded: then 34 pass), the V3 suite passes 72 and skips 28 with their reasons, and the V2 suite passes 15, skips 9 and has the 2 data failures noted above.

## Requirements and installation

The project was developed and tested on **Windows with PowerShell**, Python 3.11 and, for training, an NVIDIA GPU with 8 GB. The environment lives inside the project. `scripts/setup.ps1` creates `.venv` with `py -3.11 -m venv .venv`, installs torch 2.7.1 (CUDA 12.8 wheel) and then `requirements.txt`. The local model snapshots (SciBERT, MiniLM) and the datasets must be present as described in [docs/final/DATASET_PROVENANCE.md](docs/final/DATASET_PROVENANCE.md). Everything runs offline afterwards.

**macOS / Linux (not tested).** The orchestrator `run_final.ps1` is Windows-specific. The Python entry points are portable; the equivalent set-up is:
```bash
python3.11 -m venv .venv
. .venv/bin/activate
pip install torch==2.7.1   # choose the CPU or CUDA build for your platform from pytorch.org
pip install -r requirements.txt
python -m pytest -q tests
python -m streamlit run demo/pages/1_FINAL_JRV.py --server.headless true
python tools/voyage/build_voyage.py   # needs the local artifacts/ results file
```

## Tested commands (Windows PowerShell)

Run these from the project root. Each one was run successfully for this submission on the author's machine, with the local data, checkpoint and run folders present (see [What runs from a fresh clone](#what-runs-from-a-fresh-clone)).

* Verify the submission (tests, independent verification, consistency, ledger status):
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\run_final.ps1 -Stage verify
  ```
* Re-execute the final notebook and the agentic supplement (project venv kernel; also exports HTML):
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\run_final.ps1 -Stage notebook
  ```
* Rebuild the PDF report:
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\run_final.ps1 -Stage report
  ```
* Re-run the independent verification only:
  ```powershell
  .\.venv\Scripts\python.exe scripts\phase2_independent_verify.py
  ```
* Check frozen-artifact fingerprints against the Phase 2 ledger:
  ```powershell
  .\.venv\Scripts\python.exe scripts\phase2_ledger.py after
  ```
* Launch the Streamlit demo:
  ```powershell
  .\.venv\Scripts\python.exe -m streamlit run demo\pages\1_FINAL_JRV.py --server.headless true
  ```
* Show run status:
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\run_final.ps1 -Status
  ```
* Open the Interactive Evidence Voyage (offline, in the default browser):
  ```powershell
  Start-Process "PaperSentry_Interactive_Evidence_Voyage.html"
  ```
* Rebuild the voyage and verify every recorded number against its artifact (D-055):
  ```powershell
  .\.venv\Scripts\python.exe tools\voyage\build_voyage.py; .\.venv\Scripts\python.exe tools\voyage\verify_voyage.py
  ```

**Notebook.** Open `notebooks/PaperSentry_Final.ipynb` in Jupyter or VS Code with the kernel *PaperSentry (project venv)*, or read the executed export `notebooks/PaperSentry_Final.html`. `RUN_TRAINING = False` loads the frozen artifacts.

**Demo.** The demo command above serves the app on http://localhost:8501. It loads the checkpoint named in the freeze manifest, verifies its SHA-256, and shows retrieved abstracts, labels with calibrated confidence, highlighted rationale sentences, Integrated Gradients attributions and a limitations panel. It is a research prototype and not medical advice.

## Reproducibility

The project uses one training seed (231000814), nested grouped 5-fold cross-validation, a pre-registered freeze manifest and a sealed reserve opened once. Every number above is produced by scripts from saved artifacts and recomputed by an independent script. Frozen artifacts are fingerprinted before and after the submission phase. See [docs/final/REPRODUCIBILITY.md](docs/final/REPRODUCIBILITY.md).

## Limitations

The main points are:
* The reserve result is below the CV mean.
* There is no confirmed advantage over E1_CAL on the reserve.
* Mined negatives are unjudged, so their labels may be noisy.
* Training used a single seed, and the corpus is closed.
* The audits were AI-assisted.
* The PubMed models were trained on a 2,500-abstract subset (1.3% of the training split).
* The reserve timeline rests on git commit timestamps set by the author's machine, which are not independently attested.
* The registration number is published intentionally and was also used as the random seed.

The full list is in [docs/final/LIMITATIONS.md](docs/final/LIMITATIONS.md).

## Datasets and citations

* **SciFact:** Wadden, D., Lin, S., Lo, K., Wang, L. L., van Zuylen, M., Cohan, A., Hajishirzi, H. (2020). *Fact or Fiction: Verifying Scientific Claims.* EMNLP. https://aclanthology.org/2020.emnlp-main.609/ · https://github.com/allenai/scifact.
  **Licence: two statements.** The upstream `LICENSE.md` (since 2023-09-28) gives the claims **CC BY 4.0** and the corpus abstracts **ODC-By 1.0**, because the abstracts are part of S2ORC. The original 2020 release and the Hugging Face dataset card give **CC BY-NC 2.0**. PaperSentry uses SciFact for non-commercial academic purposes, which is consistent with either reading. The frozen record `v3/protocol/licences.json` keeps the old statement; see [docs/final/LICENCES_CORRECTION.md](docs/final/LICENCES_CORRECTION.md).
* **S2ORC** (source of the SciFact abstracts): Lo, K., Wang, L. L., Neumann, M., Kinney, R., Weld, D. S. (2020). *S2ORC: The Semantic Scholar Open Research Corpus.* ACL. https://aclanthology.org/2020.acl-main.447/. Abstract sentences reproduced as examples in the notebooks and the voyage are attributed to S2ORC / Semantic Scholar (ODC-By 1.0) and SciFact.
* **PubMed 200k RCT:** Dernoncourt, F., Lee, J. Y. (2017). *PubMed 200k RCT: a Dataset for Sequential Sentence Classification in Medical Abstracts.* IJCNLP. https://aclanthology.org/I17-2052/ · https://github.com/Franck-Dernoncourt/pubmed-rct. No licence was found upstream; used only by the earlier STANDARD stage, and its text is not redistributed.
* **SciBERT:** Beltagy, I., Lo, K., Cohan, A. (2019). EMNLP-IJCNLP. https://aclanthology.org/D19-1371/ (Apache 2.0). **MiniLM:** sentence-transformers/all-MiniLM-L6-v2 (Apache 2.0).

## Licence

PaperSentry's own code is released under the [MIT licence](LICENSE). Datasets, dataset excerpts, model weights and other third-party content keep their own licences: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). To cite the project, use [CITATION.cff](CITATION.cff).

## AI assistance

This project was built with AI assistance (Claude Code). The instructions given to the AI coding assistant (`AGENTS.md`, `CLAUDE.md`) are kept locally and are no longer tracked from D-063 on; they remain in the git history up to commit e41b403. Audits and claim grouping were AI-assisted, as stated in the limitations, and every reported number is produced by scripts from saved artifacts.

## Earlier project stages

The STANDARD, V2 and V3 stages, with their runbooks and protocols, are documented in `docs/` and `v3/`. Their artifacts are frozen and unchanged.

## Student

Mahmoud Maher, registration number 231000814, Natural Language Processing.
