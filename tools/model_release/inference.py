"""PaperSentry FINAL_JRV: reference inference for the published bundle (claim + abstract -> label, rationale).

Self-contained: needs only torch, transformers, safetensors and numpy. Every function below is copied from the
PaperSentry repository (https://github.com/Mahmoud-Maher-Elsaid/PaperSentry, commit 73ed964). The source files'
SHA-256 values equal those recorded in the freeze manifest (FREEZE_MANIFEST.json, "source_sha256"):
  Encoder.windows / Encoder.encode   <- v3/src/final_jrv/data.py
  JointVerifier.forward, collate     <- v3/src/final_jrv/model.py (inference fields only)
  infer                              <- v3/src/final_jrv/train.py (INFER_BATCH = 64)
  softmax_t, aggregate_abstract      <- v3/src/final_jrv/decide.py
The only change is how the encoder is built: from this bundle's config.json (AutoModel.from_config) instead of a
local SciBERT snapshot, after which every weight is loaded from model.safetensors (strict, no missing keys).

Usage:
    from inference import load
    model = load("path/to/bundle")           # or a hf_hub_download / snapshot_download folder
    result = model.verify_abstract(claim, title, sentences)
    # {"label": "SUPPORT" | "CONTRADICT" | "NEI", "rationale": [sentence indices], "confidence": float, ...}

This file: MIT licence, Copyright (c) 2026 Mahmoud Maher (as the PaperSentry code base). The model weights it loads
are CC BY-NC 4.0: research and education only, not for commercial use. Not medical advice.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

LABELS = ("NEI", "SUPPORT", "CONTRADICT")
MAX_SENTENCES = 3
INFER_BATCH = 64


# ---------------------------------------------------------------- input construction (v3/src/final_jrv/data.py)
@dataclass
class Encoded:
    input_ids: list
    token_type_ids: list
    sep_index: list               # closing [SEP] of each kept sentence
    kept: int                     # number of sentences in this window
    total: int                    # sentences in the abstract
    first_truncated: bool = False
    offset: int = 0               # abstract index of the window's first sentence


class Encoder:
    """[CLS] claim [SEP] title [SEP] s1 [SEP] ... sn [SEP]. Abstracts that do not fit max_len are split into
    consecutive whole-sentence windows (each re-reads the claim and title); only a single sentence longer than a
    whole window is truncated."""

    def __init__(self, tokenizer, max_len: int, claim_max: int = 64, title_max: int = 48):
        self.tok = tokenizer
        self.max_len = max_len
        self.claim_max = claim_max
        self.title_max = title_max
        self.cache: dict = {}

    def _ids(self, text: str) -> list:
        if text not in self.cache:
            self.cache[text] = self.tok(text, add_special_tokens=False)["input_ids"]
        return self.cache[text]

    def windows(self, claim: str, title: str, sentences: list[str]) -> list[Encoded]:
        out, start = [], 0
        while True:
            e = self.encode(claim, title, sentences, start)
            out.append(e)
            start += e.kept
            if start >= len(sentences) or e.kept == 0:
                return out

    def encode(self, claim: str, title: str, sentences: list[str], start: int = 0) -> Encoded:
        cls, sep = self.tok.cls_token_id, self.tok.sep_token_id
        head = [cls, *self._ids(claim)[:self.claim_max], sep]
        ids = head + self._ids(title)[:self.title_max] + [sep]
        types = [0] * len(head) + [1] * (len(ids) - len(head))
        seps, first_truncated = [], False
        for i, sentence in enumerate(sentences[start:]):
            piece = self._ids(sentence)
            room = self.max_len - len(ids) - 1
            if len(piece) > room:
                if i == 0 and room > 0:
                    piece, first_truncated = piece[:room], True
                else:
                    break
            ids += [*piece, sep]
            types += [1] * (len(piece) + 1)
            seps.append(len(ids) - 1)
        return Encoded(ids, types, seps, len(seps), len(sentences), first_truncated, start)


# ---------------------------------------------------------------- model (v3/src/final_jrv/model.py)
class JointVerifier(nn.Module):
    """One SciBERT encoder, a label head on [CLS] and a rationale head on each sentence's closing [SEP]."""

    def __init__(self, encoder_config, dropout: float = 0.1, rationale_head: bool = True):
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_config(encoder_config)
        hidden = self.encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.label_head = nn.Linear(hidden, 3)
        self.rationale_head = nn.Linear(hidden, 1) if rationale_head else None

    def forward(self, input_ids, attention_mask, token_type_ids, sep_index, sep_mask):
        states = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                              token_type_ids=token_type_ids).last_hidden_state
        label_logits = self.label_head(self.drop(states[:, 0]))
        if self.rationale_head is None:
            return label_logits, torch.zeros(sep_index.shape, device=states.device, dtype=label_logits.dtype)
        gathered = torch.gather(states, 1, sep_index.unsqueeze(-1).expand(-1, -1, states.size(-1)))
        rationale_logits = self.rationale_head(self.drop(gathered)).squeeze(-1)
        return label_logits, rationale_logits.masked_fill(~sep_mask, -1e4)


def collate(batch: list, pad_id: int, device=None) -> dict:
    """Inference fields of v3/src/final_jrv/model.py collate (identical tensors)."""
    width = max(len(e.input_ids) for e in batch)
    sents = max(1, max(len(e.sep_index) for e in batch))
    n = len(batch)
    ids = torch.full((n, width), pad_id, dtype=torch.long)
    types = torch.zeros((n, width), dtype=torch.long)
    mask = torch.zeros((n, width), dtype=torch.long)
    sep_index = torch.zeros((n, sents), dtype=torch.long)
    sep_mask = torch.zeros((n, sents), dtype=torch.bool)
    for i, e in enumerate(batch):
        ids[i, :len(e.input_ids)] = torch.tensor(e.input_ids)
        types[i, :len(e.input_ids)] = torch.tensor(e.token_type_ids)
        mask[i, :len(e.input_ids)] = 1
        sep_index[i, :len(e.sep_index)] = torch.tensor(e.sep_index, dtype=torch.long)
        sep_mask[i, :len(e.sep_index)] = True
    out = {"input_ids": ids, "attention_mask": mask, "token_type_ids": types, "sep_index": sep_index,
           "sep_mask": sep_mask}
    if device is not None:
        out = {k: v.to(device, non_blocking=True) for k, v in out.items()}
    return out


def infer(model, encoded: dict, keys: list, device, pad_id: int, use_bf16: bool) -> dict:
    """keys: (claim, doc) -> list of windows (offset, label_logits np[3], rationale_probs np[window sentences]).
    As v3/src/final_jrv/train.py: windows sorted by length, batches of INFER_BATCH, bf16 autocast on CUDA."""
    model.eval()
    flat = [(k, e) for k in keys for e in encoded[k]]
    order = sorted(flat, key=lambda ke: len(ke[1].input_ids))
    windows: dict = {}
    for i in range(0, len(order), INFER_BATCH):
        chunk = order[i:i + INFER_BATCH]
        batch = collate([e for _, e in chunk], pad_id, device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16 if use_bf16 else torch.float16,
                                             enabled=device.type == "cuda"):
            label_logits, rat_logits = model(batch["input_ids"], batch["attention_mask"], batch["token_type_ids"],
                                             batch["sep_index"], batch["sep_mask"])
        label_logits = label_logits.float().cpu().numpy()
        rat = torch.sigmoid(rat_logits.float()).cpu().numpy()
        for j, (k, e) in enumerate(chunk):
            probs = rat[j, :e.kept] if model.rationale_head is not None else np.zeros(e.kept)
            windows.setdefault(k, []).append((e.offset, label_logits[j], probs))
    return {k: sorted(windows[k], key=lambda w: w[0]) for k in keys}


# ---------------------------------------------------------------- decision rule (v3/src/final_jrv/decide.py)
def softmax_t(logits, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


@dataclass
class Decision:
    label: str
    sentences: list
    confidence: float
    conflict: bool
    sentence_probs: list | None = None


def aggregate_abstract(windows: list, temperature: float, tau_label: float, tau_rat: float | None) -> Decision:
    """A window passes if its argmax is not NEI, max(P_sup, P_con) >= tau_label and some sentence has
    P_rat >= tau_rat. Label: the passing window with the highest max(P_sup, P_con); none passing -> NEI.
    Rationale: sentences with P_rat >= tau_rat from passing windows with the abstract label, top 3, in document
    order. Confidence: the winning window's calibrated probability; for NEI 1 - max directional probability."""
    passing, best_directional = [], 0.0
    for offset, logits, rat in windows:
        p = softmax_t(logits, temperature)
        directional = float(max(p[1], p[2]))
        best_directional = max(best_directional, directional)
        top = int(np.argmax(p))
        if top == 0 or directional < tau_label:
            continue
        if tau_rat is not None and (rat is None or not len(rat) or float(np.max(rat)) < tau_rat):
            continue
        passing.append((directional, top, offset, rat))
    sentence_probs = _sentence_probs(windows)
    if not passing:
        return Decision("NEI", [], 1.0 - best_directional, False, sentence_probs)
    winner = max(passing, key=lambda w: (w[0], -w[2]))
    label = winner[1]
    conflict = len({w[1] for w in passing}) > 1
    chosen = []
    if tau_rat is not None:
        candidates = [(float(r), w[2] + i) for w in passing if w[1] == label for i, r in enumerate(w[3])
                      if r >= tau_rat]
        chosen = sorted(i for _, i in sorted(candidates, key=lambda c: (-c[0], c[1]))[:MAX_SENTENCES])
    return Decision(LABELS[label], chosen, winner[0], conflict, sentence_probs)


def _sentence_probs(windows: list) -> list | None:
    if any(w[2] is None for w in windows):
        return None
    total = max(w[0] + len(w[2]) for w in windows)
    out = [0.0] * total
    for offset, _, rat in windows:
        for i, r in enumerate(rat):
            out[offset + i] = float(r)
    return out


# ---------------------------------------------------------------- loading
class FinalJRV:
    def __init__(self, folder, device: str | None = None):
        from safetensors.torch import load_file
        from transformers import AutoTokenizer, BertConfig

        folder = Path(folder)
        self.config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        self.calibration = json.loads((folder / "calibration.json").read_text(encoding="utf-8"))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(str(folder), local_files_only=True)
        inp = self.config["input"]
        self.encoder = Encoder(self.tokenizer, inp["max_len"], inp["claim_max_tokens"], inp["title_max_tokens"])
        heads = self.config["heads"]
        model = JointVerifier(BertConfig.from_dict(self.config["encoder"]), heads["dropout"],
                              rationale_head=heads["rationale_head"] is not None)
        model.load_state_dict(load_file(str(folder / "model.safetensors"), device="cpu"), strict=True)
        self.model = model.to(self.device).eval()

    @property
    def decision(self) -> dict:
        c = self.calibration
        return {"temperature": c["temperature"], "tau_label": c["tau_label"], "tau_rat": c["tau_rat"], "k": c["k"]}

    def windows(self, claim: str, title: str, sentences: list[str]) -> list:
        """Window outputs (offset, label logits, rationale probabilities) for one abstract."""
        encoded = self.encoder.windows(claim, title, sentences)
        return infer(self.model, {(0, 0): encoded}, [(0, 0)], self.device, self.tokenizer.pad_token_id,
                     self.device.type == "cuda")[(0, 0)]

    def verify_abstract(self, claim: str, title: str, sentences: list[str]) -> dict:
        d = self.decision
        windows = self.windows(claim, title, sentences)
        dec = aggregate_abstract(windows, d["temperature"], d["tau_label"], d["tau_rat"])
        return {"label": dec.label, "rationale": dec.sentences, "confidence": float(dec.confidence),
                "window_label_conflict": dec.conflict, "sentence_probabilities": dec.sentence_probs,
                "windows": len(windows)}


def load(folder, device: str | None = None) -> FinalJRV:
    return FinalJRV(folder, device)
