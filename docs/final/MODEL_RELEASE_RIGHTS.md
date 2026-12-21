# Model release rights: PaperSentry FINAL_JRV on the Hugging Face Hub (Gate G1, D-062)

**Checked:** 2026-12-21, 00:20 UTC, from primary sources (GitHub API, Hugging Face Hub API, the official SciFact
download).

**Decision:** publish the fine-tuned weights, configuration, calibration and model card under **CC BY-NC 4.0**, with
the SciBERT Apache-2.0 licence text, a NOTICE file, and attribution for SciFact and S2ORC.

**Result:** G1 passed. No source forbids this release.

## Evidence

| Item | Primary source (revision, date) | What it says | Resolution |
|---|---|---|---|
| Base model weights and code: SciBERT | github.com/allenai/scibert, `master` at 06793f7 (2020-06-14); `LICENSE.txt` blob 261eeb9 (GitHub SPDX: Apache-2.0); no NOTICE file in the repository | Apache License 2.0 | Apache-2.0 §4 allows derivative works, including under added terms for one's own modifications, if the licence is supplied, modifications are stated and notices kept. The bundle ships `LICENSE-APACHE-2.0-SciBERT.txt` (byte copy of the upstream `LICENSE.txt`, SHA-256 c71d239d…) and a `NOTICE` that names SciBERT and states the modifications. |
| SciBERT on the Hub (exact snapshot used) | huggingface.co/allenai/scibert_scivocab_uncased, revision 24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1 (modified 2022-10-03) | The card has no licence tag; it says "The original repo can be found here" (the GitHub repository above) and asks for the EMNLP 2019 citation | Treated as released under the original repository's Apache-2.0 licence; cited as requested. |
| Tokenizer vocabulary | `vocab.txt` of the same snapshot (SHA-256 f0a65034…) | Part of SciBERT (Apache-2.0) | Shipped unchanged. `tokenizer_config.json` and `special_tokens_map.json` only state the tokenizer settings. |
| Training data: SciFact claims and annotations | github.com/allenai/scifact `LICENSE.md`: changed in 7e07702 and a5254a1 (2023-09-28), unchanged at `master` 68b98a5 (2023-10-15); first version a61d485 (2020-07-30); GitHub SPDX: NOASSERTION | Current: claims and evidence annotations "released under CC BY 4.0". First version and Hugging Face card (allenai/scifact revision 1fe5466, 2023-12-21, tag `license:cc-by-nc-2.0`): CC BY-NC 2.0 | The two statements disagree, so the conservative choice is a **non-commercial** licence for the weights, which is consistent with both. SciFact is cited. No claim text is redistributed with the model. |
| Corpus abstracts | Same `LICENSE.md` | Abstracts "are part of the Semantic Scholar S2ORC dataset" under ODC-By 1.0 | Attribution to S2ORC (Lo et al., ACL 2020) in the card and NOTICE. No abstract is redistributed. The demo downloads the corpus from the official SciFact release. |
| Official SciFact release file | https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz: HTTP 200, 3,115,079 bytes, Last-Modified 2021-01-26 | SHA-256 11c62128…6be, identical to the project's own copy (`data/archives/data.tar.gz`) | `scripts/download_scifact.py` refuses any other hash. |
| Retriever: MiniLM | huggingface.co/sentence-transformers/all-MiniLM-L6-v2, revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 (still downloadable at that revision) | Tag `license:apache-2.0` | Used off the shelf (not fine-tuned) and not redistributed. Users download it from its original repository at the pinned revision; all 6 file hashes are checked. |

## Licence of each published file

- **CC BY-NC 4.0:** `model.safetensors`, `config.json`, `calibration.json` and `README.md` (the model card).
  `LICENSE` holds the official legal code: creativecommons.org/licenses/by-nc/4.0/legalcode.txt, 19,347 bytes,
  SHA-256 41003d4a….
- **MIT:** `inference.py`, which is PaperSentry code. Its header says so.
- **Apache-2.0:** `vocab.txt` (SciBERT) and the base weights inside the fine-tuned encoder. The licence is in
  `LICENSE-APACHE-2.0-SciBERT.txt`.
- **Notices:** `NOTICE` lists the base-model attribution and modifications, the training-data licences, and the
  S2ORC attribution.

## Privacy and protocol checks (all passed)

- **Checkpoint.** A pure state dict of 203 float32 tensors (encoder, label head, rationale head). It contains no
  optimizer, scheduler or RNG state, and no pickled objects other than the tensor map. Its only strings are tensor
  key names and the storage location `cuda:0`. No path, user name, e-mail address or secret.
- **Bundle files.** Every text file was scanned for absolute paths, e-mail addresses, tokens and the author's private
  addresses, plus the project's reserve leak scan (claim-ID patterns and reserve claim-text prefixes, held in memory
  only). Result: 0 findings. The only pattern hit is the ordinary English word "outlook", which appears as a token
  in SciBERT's unchanged `vocab.txt`.
- **Safetensors header.** Metadata is `format: pt` plus the frozen checkpoint's SHA-256.
- **Model card.** Checked by `tools/model_release/model_card.py --check`: every number is a value from
  `summary.json`, the freeze manifest or the training report; no leak findings; no private strings.
- **Author name.** "Mahmoud Maher" appears by intention. No e-mail address appears.
