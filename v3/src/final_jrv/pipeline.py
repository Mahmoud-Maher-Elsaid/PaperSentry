"""Inference pipeline used by the notebook and the Streamlit app: retrieve -> verify -> decide -> explain.

Loads the frozen system named by FREEZE_MANIFEST.json (hash-checked). Tier 1 uses the joint verifier; Tiers 2/3 use
the saved E1 verifier + ranker with the frozen decision settings.
"""

import numpy as np

from final_jrv.config import RESULTS, ROOT, load, read_json, sha256_file
from final_jrv.decide import aggregate_abstract, softmax_t


class Pipeline:
    def __init__(self, device_name: str | None = None, manifest_path=None):
        import torch
        from transformers import AutoTokenizer

        from final_jrv.config import scibert_path
        from final_jrv.data import Encoder

        self.manifest = read_json(manifest_path or RESULTS / "FREEZE_MANIFEST.json")
        for name, item in self.manifest["files"].items():
            if sha256_file(ROOT / item["path"]) != item["sha256"]:
                raise ValueError(f"Frozen file {name} failed SHA-256 verification.")
        self.device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tier = self.manifest["choice"]["tier"]
        self.decision = self.manifest["decision"]
        from papersentry_v3.access import shared_corpus
        from papersentry_v3.retrieval import hybrid

        self.documents = shared_corpus()
        self.retriever = hybrid(self.device.type)
        self.tokenizer = AutoTokenizer.from_pretrained(str(scibert_path()), local_files_only=True)
        cfg = load()
        self.encoder = Encoder(self.tokenizer, self.manifest["preprocessing"]["max_len"],
                               cfg["input"]["claim_max_tokens"], cfg["input"]["title_max_tokens"])
        if self.tier == 1:
            from final_jrv.train import load_model

            cand = cfg["candidates"][self.manifest["choice"]["candidate"]]
            self.has_rat = cand["rationale_lambda"] > 0
            self.model = load_model((ROOT / self.manifest["files"]["weights"]["path"]).parent, self.device,
                                    self.has_rat)
        else:
            from papersentry_v3 import trainer

            folder = (ROOT / self.manifest["files"]["verifier"]["path"]).parents[1]
            self.verifier = trainer.load("verifier", folder / "verifier", self.device)
            self.ranker = trainer.load("ranker", folder / "ranker", self.device)

    def verify(self, claim: str, k: int | None = None) -> list[dict]:
        k = k or self.decision["k"]
        hits = self.retriever.search(claim, k)
        out = []
        for rank, hit in enumerate(hits):
            d = self.documents[hit.doc_id]
            windows, chosen_e1 = self._windows(claim, hit.doc_id)
            temperature = self.decision.get("temperature", 1.0)
            if self.tier == 3:   # E1 as frozen: argmax verifier, E1 ranker rationale
                z = windows[0][1]
                label = ["NEI", "SUPPORT", "CONTRADICT"][int(np.argmax(z))]
                dec = aggregate_abstract(windows, 1.0, 0.0, None)
                sentences, confidence = (chosen_e1 if label != "NEI" else []), float(softmax_t(z).max())
                sentence_probs = [float(x) for x in windows[0][2]]
            else:
                dec = aggregate_abstract(windows, temperature, self.decision["tau_label"], self.decision["tau_rat"])
                label, sentences, confidence, sentence_probs = (dec.label, dec.sentences, dec.confidence,
                                                                dec.sentence_probs)
            best = max(windows, key=lambda w: (float(max(softmax_t(w[1], temperature)[1:])), -w[0]))
            out.append({"rank": rank + 1, "doc_id": hit.doc_id, "title": d["title"], "abstract": d["abstract"],
                        "label": label, "confidence": float(confidence), "rationale": sentences,
                        "probabilities": dict(zip(("NEI", "SUPPORT", "CONTRADICT"),
                                                  map(float, softmax_t(best[1], temperature)), strict=True)),
                        "sentence_probabilities": sentence_probs, "window_label_conflict": dec.conflict,
                        "windows": len(windows), "retrieval_score": float(getattr(hit, "score", 0.0))})
        return out

    def _windows(self, claim: str, doc: int):
        """Window outputs (offset, logits, rationale probs) exactly as in evaluation."""
        d = self.documents[doc]
        if self.tier == 1:
            from final_jrv.train import infer

            encoded = self.encoder.windows(claim, d["title"], d["abstract"])
            return infer(self.model, {(0, doc): encoded}, [(0, doc)], self.device, self.tokenizer.pad_token_id,
                         self.device.type == "cuda")[(0, doc)], None
        from papersentry_v2.inputs import evidence_span
        from papersentry_v3 import evaluate as v3_evaluate

        from papersentry.models.examples import Example

        probs = self.ranker.probabilities([Example(claim, 0, "0", pair=s) for s in d["abstract"]])[:, 1]
        chosen = v3_evaluate._rationale(probs, 3, 0.5)
        logits = self.verifier.logits([Example(claim, 0, "0", pair=evidence_span(d, chosen))])[0]
        return [(0, np.asarray(logits, dtype=np.float64), np.asarray(probs, dtype=np.float64))], chosen

    def explain(self, claim: str, doc: int, target: str) -> dict | None:
        """IG on the window that decided the abstract (highest directional probability)."""
        if self.tier != 1 or target == "NEI":
            return None
        from final_jrv.explain import explain

        d = self.documents[doc]
        encoded = self.encoder.windows(claim, d["title"], d["abstract"])
        windows, _ = self._windows(claim, doc)
        t = self.decision.get("temperature", 1.0)
        best = max(range(len(windows)), key=lambda i: (float(max(softmax_t(windows[i][1], t)[1:])), -i))
        return explain(self.model, self.tokenizer, encoded[best], target, self.device)
