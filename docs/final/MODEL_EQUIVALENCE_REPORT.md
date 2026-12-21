# Model equivalence report: published bundle vs frozen FINAL_JRV (Gate G2, D-062)

**Result:** G2 passed. The published bundle is the frozen model.
- Every weight is identical.
- The tokenizer is identical.
- Logits, rationale probabilities and decisions are bit-identical on development claims, on CPU and on CUDA.
- The demo outputs saved in the executed notebook are reproduced exactly.

No reserve claim was read. Development claims come from the cross-validation training pool, which excludes the
sealed reserve by construction. Candidate abstracts come from the frozen retrieval pools (`v3/runs/FINAL_JRV/
pools.json`, hybrid BM25 + MiniLM, depth 20).

**Scripts:**
- `tools/model_release/build_bundle.py` builds the bundle.
- `tools/model_release/equivalence.py` proves equivalence.
- `tools/model_release/check_public_mode.py` checks the demo's public mode.

Reports were written under `.tmp/hub_build/` (not committed). The numbers are copied below.

## Derived and copied files

| Bundle file | Relation to frozen files |
|---|---|
| `model.safetensors` | **Derived.** Weights-only export of the frozen checkpoint `v3/runs/FINAL_JRV/FINAL_A/best.pt` (SHA-256 458c0699…adc3; verified against the freeze manifest before export). Method: `torch.load(weights_only=True)`, then `safetensors.torch.save_file` of the same 203 tensors (float32, unchanged dtype). The header metadata records the source SHA-256. |
| `calibration.json` | **Byte-identical** copy of `v3/runs/FINAL_JRV/FINAL_A/calib.json` (SHA-256 0f16a36a…fb1f). It contains no path or private text. T, τ_label, τ_rat and k equal the freeze manifest's `decision`. |
| `vocab.txt` | **Byte-identical** copy of the SciBERT snapshot's `vocab.txt` (revision 24f92d3, SHA-256 f0a65034…). |
| `tokenizer_config.json`, `special_tokens_map.json` | **Derived.** The snapshot has no tokenizer config, so these state the settings `AutoTokenizer` derived from it (`BertTokenizer`, lower-casing, the standard special tokens). There is deliberately no `tokenizer.json`: the fast tokenizer is built from `vocab.txt`, as in training. |
| `config.json` | Written from the frozen configuration, the freeze manifest and the SciBERT `config.json` (encoder architecture unchanged). It contains no paths. |
| `inference.py` | Reference code copied from `v3/src/final_jrv/data.py`, `model.py`, `train.py` and `decide.py`. Their SHA-256 values equal the freeze manifest's `source_sha256` (asserted at build time). Only the encoder construction differs (`AutoModel.from_config` instead of a local snapshot), followed by a strict load of every weight. |

`MANIFEST.json` (in the bundle) and `models/PUBLIC_MODEL_MANIFEST.json` (in git) give every file's SHA-256 and size.
For derived weights they also give the frozen source hash.

## Checks

| Check | Result |
|---|---|
| Tensors: `model.safetensors` vs frozen `best.pt` | 203 / 203 tensors `torch.equal`, same dtype (float32); 0 missing, 0 unexpected keys |
| Tokenizer: bundle vs frozen snapshot, `add_special_tokens=False` | identical token IDs on 51,185 texts (every corpus title and sentence and the development claims); same `[CLS]`, `[SEP]` and `[PAD]` IDs |
| Logits on CPU: frozen path (`final_jrv.train.load_model` + `infer` + `decide.aggregate_abstract`, as `Pipeline`) vs bundle path (`inference.py`), 50 development claims × top-5 frozen pool candidates | 250 / 250 pairs with bit-identical label logits and rationale probabilities (max \|Δ\| = 0.0); 250 / 250 equal decisions (label, rationale indices, confidence, conflict flag). Both encoders use SDPA attention. |
| Logits on CUDA (bf16 autocast, as in evaluation) | the same: 250 / 250 bit-identical, 250 / 250 equal decisions |
| Saved demo outputs: `notebooks/PaperSentry_Final.ipynb` (4 development claims, CUDA) | all 4 claims × 3 retrieved abstracts reproduced by the bundle: doc IDs, labels, rationale indices, confidences to the printed 2 decimals, and the rationale sentence probabilities to 2 decimals |
| Demo claims of the earlier Streamlit checks (development claims 12, 28, 32) | public-bundle mode (`demo/public_bundle.py`) equals the frozen `Pipeline`: same doc IDs, labels and rationales, confidence difference exactly 0, on CPU and on CUDA |

## Public mode: data and retrieval rebuilt from public sources

- **Corpus.** The official SciFact release downloaded from S3 is byte-identical to the project's archive (SHA-256
  11c62128…). The extracted `corpus.jsonl` matches the project's copy (SHA-256 b8d6c896…).
- **Retriever.** MiniLM was downloaded anonymously from `sentence-transformers/all-MiniLM-L6-v2` at revision
  1110a243. All 6 files equal the hashes recorded in `models/assets.json`.
- **Retrieval reproduced.** BM25 and the dense index were rebuilt locally with the repository's own classes. On 50
  development claims, the rebuilt hybrid retrieval returns exactly the frozen top-20 pool for every claim, both on CPU
  and on CUDA queries (50 / 50 at top-20 and top-3).
- **Explained, non-affecting difference.** The rebuilt dense corpus vectors are not bit-identical to the frozen
  index, which was built on the GPU: the maximum absolute difference is 2.5 × 10⁻⁷ (float32 CPU vs GPU arithmetic),
  with identical document order. This changes no ranking in the 50-claim check above.
