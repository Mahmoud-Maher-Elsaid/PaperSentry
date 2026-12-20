# Dataset provenance (FINAL_JRV)

| Dataset | Source | Licence (primary sources; see [LICENCES_CORRECTION.md](LICENCES_CORRECTION.md)) | Use in FINAL_JRV |
|---|---|---|---|
| SciFact claims and corpus | Wadden et al., 2020, EMNLP; https://github.com/allenai/scifact | Two statements: upstream `LICENSE.md` (since 2023-09-28) gives claims CC BY 4.0 and corpus abstracts ODC-By 1.0 (from S2ORC); the original 2020 release and the Hugging Face card give CC BY-NC 2.0. PaperSentry's non-commercial academic use is consistent with either. | 658-claim development pool (training, CV, calibration); 117-claim sealed internal reserve (one confirmatory evaluation); 5,183-abstract corpus for retrieval |
| SciFact official test/dev labels | the same | the same | **not used** (`EXPLORATORY_ACCESS: scifact_dev` was never logged) |
| PubMed 200k RCT | Dernoncourt and Lee, 2017, IJCNLP; https://github.com/Franck-Dernoncourt/pubmed-rct | no licence found (no licence file upstream; some abstracts may be copyrighted); raw data not redistributed | **not used by FINAL_JRV**; its STANDARD sentence-classification metrics are reported in a separate section and are never mixed with claim-verification metrics |
| SciBERT (allenai/scibert_scivocab_uncased @ 24f92d3) | local snapshot, hashes in `models/assets.json` | Apache 2.0 (allenai/scibert repository; the Hugging Face card has no licence tag) | base encoder; pretrained on scientific text, with no SciFact labels |
| all-MiniLM-L6-v2 (@ 1110a24) | local snapshot | Apache 2.0 | off-the-shelf dense retriever (never fine-tuned) |

No external fine-tuned checkpoints (MultiVerS, NLI or claim-verification models) are used. Nothing is downloaded.

**What git receives.** Results files hold aggregate metrics and claim and document **IDs**; the datasets themselves are not committed. A few **development** claims and abstract sentences are reproduced as worked examples in the executed notebooks (and their HTML exports), the Interactive Evidence Voyage, `tools/voyage/recorded_inference.json` and one audit document. None of them contains a reserve claim ID or text (checked by `scripts/phase2_consistency.py`).

**Attribution for reproduced excerpts.** Abstract sentences come from the SciFact corpus (Wadden et al., 2020), which is derived from S2ORC, the Semantic Scholar Open Research Corpus (Lo et al., 2020, ACL), licensed under ODC-By 1.0. Claims come from SciFact (CC BY 4.0; CC BY-NC 2.0 in the original release). The full list of third-party licences is in [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md).

**Frozen licence record.** `v3/protocol/licences.json` is part of the frozen protocol and still records SciFact as CC BY-NC 2.0. It is not edited; the correction, with the primary sources and commit SHAs, is in [LICENCES_CORRECTION.md](LICENCES_CORRECTION.md).

**Checksums on record.** `data/manifests/standard.json` records the size and SHA-256 of each local archive and extracted member (e.g. `data.tar.gz`, SHA-256 `11c62128…`). `v3/protocol/sealed.json` records the sealed reserve's ID-list hash. `models/assets.json` records the snapshot file hashes. The SciFact corpus records carry no PMID or DOI fields (keys: doc_id, title, abstract, structured), so the demo cites corpus document IDs.
