# Dataset provenance (FINAL_JRV)

| Dataset | Source | Licence (as recorded in `v3/protocol/licences.json`) | Use in FINAL_JRV |
|---|---|---|---|
| SciFact claims and corpus | Wadden et al., 2020, EMNLP; https://github.com/allenai/scifact | CC BY-NC 2.0 (non-commercial research) | 658-claim development pool (training, CV, calibration); 117-claim sealed internal reserve (one confirmatory evaluation); 5,183-abstract corpus for retrieval |
| SciFact official test/dev labels | the same | the same | **not used** (`EXPLORATORY_ACCESS: scifact_dev` was never logged) |
| PubMed 200k RCT | Dernoncourt and Lee, 2017, IJCNLP; https://github.com/Franck-Dernoncourt/pubmed-rct | recorded as unverified in licences.json | **not used by FINAL_JRV**; its STANDARD sentence-classification metrics are reported in a separate section and are never mixed with claim-verification metrics |
| SciBERT (allenai/scibert_scivocab_uncased @ 24f92d3) | local snapshot, hashes in `models/assets.json` | Apache 2.0 (model card) | base encoder; pretrained on scientific text, with no SciFact labels |
| all-MiniLM-L6-v2 (@ 1110a24) | local snapshot | Apache 2.0 | off-the-shelf dense retriever (never fine-tuned) |

No external fine-tuned checkpoints (MultiVerS, NLI or claim-verification models) are used. Nothing is downloaded.

**What git receives.** Committed files hold only aggregate metrics and claim and document **IDs**. Claim and abstract text are not committed. The executed notebook (and its HTML export) is committed with outputs as required for submission. It prints a few **development** claims as examples; it contains no reserve claim IDs or text (checked by `scripts/phase2_consistency.py`).

**Checksums on record.** `data/manifests/standard.json` records the size and SHA-256 of each local archive and extracted member (e.g. `data.tar.gz`, SHA-256 `11c62128…`). `v3/protocol/sealed.json` records the sealed reserve's ID-list hash. `models/assets.json` records the snapshot file hashes. The SciFact corpus records carry no PMID or DOI fields (keys: doc_id, title, abstract, structured), so the demo cites corpus document IDs.
