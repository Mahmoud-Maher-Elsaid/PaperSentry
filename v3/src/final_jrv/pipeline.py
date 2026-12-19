"""Inference pipeline used by the notebook and the Streamlit app: retrieve -> verify -> decide -> explain.

Loads the frozen system named by FREEZE_MANIFEST.json (hash-checked). Tier 1 uses the joint verifier; Tiers 2/3 use
the saved E1 verifier + ranker with the frozen decision settings.
"""

import numpy as np

from final_jrv.config import RESULTS, ROOT, load, read_json, sha256_file
from final_jrv.decide import decide, softmax_t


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
            probs, rat, windows = self._score(claim, hit.doc_id)
            temperature = self.decision.get("temperature", 1.0)
            p = softmax_t(probs, temperature)
            if self.tier == 3:
                label = ["NEI", "SUPPORT", "CONTRADICT"][int(np.argmax(probs))]
                sentences = rat["chosen"] if label != "NEI" else []
                rat = rat["probs"]
            else:
                tau_rat = self.decision["tau_rat"]
                label, sentences = decide(p, rat, self.decision["tau_label"], tau_rat)
            out.append({"rank": rank + 1, "doc_id": hit.doc_id, "title": d["title"], "abstract": d["abstract"],
                        "label": label, "probabilities": {n: float(v) for n, v in zip(("NEI", "SUPPORT", "CONTRADICT"), p,
                                                                                     strict=True)},
                        "confidence": float(p.max()), "rationale": sentences,
                        "sentence_probabilities": None if rat is None else [float(x) for x in rat],
                        "retrieval_score": float(getattr(hit, "score", 0.0)), "windows": windows})
        return out

    def _score(self, claim: str, doc: int):
        d = self.documents[doc]
        if self.tier == 1:
            from final_jrv.train import infer

            windows = self.encoder.windows(claim, d["title"], d["abstract"])
            scores = infer(self.model, {(0, doc): windows}, [(0, doc)], self.device, self.tokenizer.pad_token_id,
                           self.device.type == "cuda")
            logits, rat = scores[(0, doc)]
            return logits, rat, windows
        from papersentry_v2.inputs import evidence_span
        from papersentry_v3 import evaluate as v3_evaluate

        from papersentry.models.examples import Example

        probs = self.ranker.probabilities([Example(claim, 0, "0", pair=s) for s in d["abstract"]])[:, 1]
        chosen = v3_evaluate._rationale(probs, 3, 0.5)
        logits = self.verifier.logits([Example(claim, 0, "0", pair=evidence_span(d, chosen))])[0]
        if self.tier == 3:
            return logits, {"probs": probs, "chosen": chosen}, None
        return logits, probs, None

    def explain(self, claim: str, doc: int, target: str) -> dict | None:
        if self.tier != 1 or target == "NEI":
            return None
        from final_jrv.explain import explain

        d = self.documents[doc]
        windows = self.encoder.windows(claim, d["title"], d["abstract"])
        scores = [softmax_t(self._window_logits(w))[1:].sum() for w in windows]
        return explain(self.model, self.tokenizer, windows[int(np.argmax(scores))], target, self.device)

    def _window_logits(self, window):
        from final_jrv.train import infer

        return infer(self.model, {(0, 0): [window]}, [(0, 0)], self.device, self.tokenizer.pad_token_id,
                     self.device.type == "cuda")[(0, 0)][0]
