"""Frozen MiniLM claim embeddings (the STANDARD dense asset, inference only, no downloads)."""

import numpy as np

from papersentry.utils.paths import local, read_json, sha256


def dense_asset() -> dict:
    asset = read_json(local("models", "assets.json"))["dense"]
    weights = local(asset["path"], "model.safetensors")
    if sha256(weights) != asset["files"]["model.safetensors"]:
        raise ValueError("Dense asset hash mismatch.")
    return asset


def encode(texts: list[str], batch: int = 64) -> np.ndarray:
    import torch
    from torch.nn.functional import normalize
    from transformers import AutoModel, AutoTokenizer

    path = local(dense_asset()["path"])
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(path, local_files_only=True).eval()
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch):
            inputs = tokenizer(texts[start:start + batch], padding=True, truncation=True, max_length=256,
                               return_tensors="pt")
            states = model(**inputs).last_hidden_state
            mask = inputs.attention_mask.unsqueeze(-1)
            vectors.append(normalize((states * mask).sum(1) / mask.sum(1).clamp_min(1), dim=1).numpy())
    return np.concatenate(vectors).astype(np.float64)
