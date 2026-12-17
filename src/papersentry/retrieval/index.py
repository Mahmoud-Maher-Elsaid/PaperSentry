"""Deterministic BM25, frozen dense cosine search, and reciprocal rank fusion."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from io import BytesIO

import numpy as np

from papersentry.data.schema import words
from papersentry.utils.paths import atomic_bytes, local, read_json, sha256, write_json


@dataclass(frozen=True)
class Hit:
    doc_id: int
    score: float


class BM25:
    def __init__(self, texts: dict[int, str], k1: float = 1.2, b: float = 0.75):
        self.ids = sorted(texts)
        counts = [Counter(words(texts[did])) for did in self.ids]
        lengths = np.array([sum(row.values()) for row in counts])
        mean_length = max(1.0, float(lengths.mean()))
        self.postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for idx, row in enumerate(counts):
            norm = k1 * (1 - b + b * lengths[idx] / mean_length)
            for token, frequency in row.items():
                self.postings[token].append((idx, frequency * (k1 + 1) / (frequency + norm)))
        self.idf = {term: np.log1p((len(counts) - len(rows) + 0.5) / (len(rows) + 0.5))
                    for term, rows in self.postings.items()}

    def search(self, query: str, k: int) -> list[Hit]:
        scores = np.zeros(len(self.ids))
        for token in sorted(set(words(query))):
            if token in self.postings:
                for idx, weight in self.postings[token]:
                    scores[idx] += self.idf[token] * weight
        indices = np.argsort(-scores, kind="stable")[:k]
        return [Hit(self.ids[i], float(scores[i])) for i in indices]


def reciprocal_rank_fusion(rankings: list[list[Hit]], k: int, constant: int = 60) -> list[Hit]:
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, hit in enumerate(ranking, 1):
            scores[hit.doc_id] += 1.0 / (constant + rank)
    return [Hit(doc, score) for doc, score in sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]]


class DenseIndex:
    """Mean-pool masked MiniLM token states, then L2-normalize for cosine search."""

    def __init__(self, texts: dict[int, str], model_path: str, device, folder, signature: str, batch: int):
        from transformers import AutoModel, AutoTokenizer

        self.ids = sorted(texts)
        self.device = device
        self.batch = batch
        self.tokenizer = AutoTokenizer.from_pretrained(local(model_path), local_files_only=True)
        self.model = AutoModel.from_pretrained(local(model_path), local_files_only=True).to(device).eval()
        target = local(folder, "dense-index.npy")
        metadata = local(folder, "dense-index.json")
        info = read_json(metadata) if metadata.exists() else {}
        if (target.is_file() and info.get("source") == signature
                and info.get("sha256") == sha256(target) and info.get("ids") == self.ids):
            self.vectors = np.load(target, allow_pickle=False)
        else:
            self.vectors = self.encode([texts[did] for did in self.ids])
            buffer = BytesIO()
            np.save(buffer, self.vectors, allow_pickle=False)
            atomic_bytes(target, buffer.getvalue())
            write_json(metadata, {"source": signature, "ids": self.ids, "sha256": sha256(target)})

    def encode(self, texts: list[str]) -> np.ndarray:
        import torch
        from torch.nn.functional import normalize

        vectors = []
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch):
                inputs = self.tokenizer(
                    texts[start:start + self.batch], padding=True, truncation=True,
                    max_length=256, return_tensors="pt",
                ).to(self.device)
                states = self.model(**inputs).last_hidden_state
                mask = inputs.attention_mask.unsqueeze(-1)
                pooled = (states * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
                vectors.append(normalize(pooled, dim=1).cpu().numpy())
        return np.concatenate(vectors)

    def search(self, query: str, k: int) -> list[Hit]:
        query_vector = self.encode([query])[0]
        scores = self.vectors @ query_vector
        return [Hit(self.ids[i], float(scores[i])) for i in np.argsort(-scores, kind="stable")[:k]]


class HybridIndex:
    def __init__(self, lexical: BM25, dense: DenseIndex):
        self.lexical = lexical
        self.dense = dense

    def search(self, query: str, k: int, method: str = "hybrid") -> list[Hit]:
        if method == "bm25":
            return self.lexical.search(query, k)
        if method == "dense":
            return self.dense.search(query, k)
        if method != "hybrid":
            raise ValueError(f"Unknown retrieval method: {method}")
        pool = max(50, k)
        return reciprocal_rank_fusion([self.lexical.search(query, pool), self.dense.search(query, pool)], k)
