# Third-party notices

PaperSentry's own code is released under the MIT licence (see [LICENSE](LICENSE)). The MIT licence does **not** cover
the datasets, model weights, dataset excerpts or third-party software listed below. Each keeps its own licence.
Sources were read on 2026-12-20 (UTC); the GitHub commit SHAs are given so each statement can be checked.

## Datasets

### SciFact (claims and corpus)

Wadden, D., Lin, S., Lo, K., Wang, L. L., van Zuylen, M., Cohan, A., Hajishirzi, H. (2020). *Fact or Fiction:
Verifying Scientific Claims.* EMNLP. https://aclanthology.org/2020.emnlp-main.609/ · https://github.com/allenai/scifact

The two primary sources disagree:

| Source | What it says |
|---|---|
| `LICENSE.md` in allenai/scifact, current version (commit `a5254a1bf108726a1704d8e191b8a7f2225a029f`, 2023-09-28; unchanged at master `68b98a56`) | **Claims and evidence annotations** (`claims_*.jsonl`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). **Abstracts** in `corpus.jsonl`: part of the Semantic Scholar [S2ORC dataset](https://github.com/allenai/s2orc), licensed under [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/). Code: Apache 2.0. |
| Original `LICENSE.md` (commit `a61d48512a6fe2adb66dc4ea10ac5d193d452198`, 2020-07-30) and the Hugging Face dataset card [allenai/scifact](https://huggingface.co/datasets/allenai/scifact) (revision `1fe54665`, tag `license:cc-by-nc-2.0`) | The SciFact dataset is released under [CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/). |

PaperSentry uses SciFact for non-commercial academic research and teaching. That use is consistent with either
statement. The protocol record `v3/protocol/licences.json` is frozen and still records CC BY-NC 2.0. The correction is
in [docs/final/LICENCES_CORRECTION.md](docs/final/LICENCES_CORRECTION.md).

**Reproduced excerpts.** A small number of SciFact development claims and abstract sentences appear as worked examples
in the notebooks (`notebooks/`), the Interactive Evidence Voyage (`PaperSentry_Interactive_Evidence_Voyage.html` and its
copy in `docs/final/`), `tools/voyage/recorded_inference.json` and one audit document. No claim or text from the sealed
reserve is reproduced. The full dataset is not redistributed.

> Abstract sentences are from the SciFact corpus (Wadden et al., 2020), which is derived from the Semantic Scholar
> Open Research Corpus, S2ORC (Lo, K., Wang, L. L., Neumann, M., Kinney, R., Weld, D. S. (2020). *S2ORC: The Semantic
> Scholar Open Research Corpus.* ACL. https://aclanthology.org/2020.acl-main.447/), licensed under ODC-By 1.0.
> Claims are from SciFact, licensed under CC BY 4.0 (CC BY-NC 2.0 in the original release and on the Hugging Face
> card).

### PubMed 200k RCT

Dernoncourt, F., Lee, J. Y. (2017). *PubMed 200k RCT: a Dataset for Sequential Sentence Classification in Medical
Abstracts.* IJCNLP. https://aclanthology.org/I17-2052/ · https://github.com/Franck-Dernoncourt/pubmed-rct

No licence was found: the repository has no licence file (GitHub reports no licence), and its README notes that some
abstracts may be protected by copyright (as stated by the U.S. National Library of Medicine). PaperSentry used it for
research only, in the earlier STANDARD stage. The raw data and per-sentence text are not redistributed; only aggregate
metrics are published.

## Pretrained models (weights not redistributed)

| Model | Revision used | Licence | Source |
|---|---|---|---|
| SciBERT `allenai/scibert_scivocab_uncased` (Beltagy, Lo, Cohan, 2019, EMNLP) | `24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1` | Apache 2.0 (repository [allenai/scibert](https://github.com/allenai/scibert/blob/master/LICENSE.txt); the Hugging Face card has no licence tag) | https://huggingface.co/allenai/scibert_scivocab_uncased |
| Sentence-Transformers `all-MiniLM-L6-v2` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | Apache 2.0 (Hugging Face tag `license:apache-2.0`) | https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 |

The PaperSentry checkpoints are fine-tuned from SciBERT. The repository does not redistribute the SciBERT or MiniLM
weights; the demo downloads MiniLM from its original repository at the revision above.

## Published model: PaperSentry FINAL_JRV (D-062)

The frozen final model is published on the Hugging Face Hub as
[Mahmoud-Maher1210/papersentry-final-jrv](https://huggingface.co/Mahmoud-Maher1210/papersentry-final-jrv), pinned
to revision `9e66e9d6b9fbc29817b722af068674106453ae56`. It is licensed separately from this repository's MIT code:

- weights, configuration, calibration and model card: **CC BY-NC 4.0**, chosen because the SciFact licence statements
  differ (see above);
- the SciBERT base model and `vocab.txt`: Apache 2.0, with the licence text and a NOTICE file shipped in the Hub
  repository;
- `inference.py`: MIT.

The training data are SciFact, with corpus abstracts from S2ORC (attributions as above). File hashes are in
[models/PUBLIC_MODEL_MANIFEST.json](models/PUBLIC_MODEL_MANIFEST.json). Rights evidence:
[docs/final/MODEL_RELEASE_RIGHTS.md](docs/final/MODEL_RELEASE_RIGHTS.md).

## Software (installed from PyPI, not vendored)

The project depends on, but does not redistribute, these packages. Their licences are as reported in the installed
package metadata.

| Package | Licence |
|---|---|
| PyTorch | BSD-3-Clause |
| transformers, huggingface-hub, safetensors, tokenizers | Apache 2.0 |
| Streamlit | Apache 2.0 |
| NumPy, SciPy, scikit-learn, joblib, pandas | BSD-3-Clause |
| Matplotlib | Matplotlib licence (PSF-based) |
| ReportLab | BSD |
| nbformat, nbconvert, ipykernel, IPython | BSD-3-Clause |
| PyYAML, pytest, ruff | MIT |
