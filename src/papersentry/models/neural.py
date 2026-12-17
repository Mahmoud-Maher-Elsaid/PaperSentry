"""Custom contextual BiLSTM and local pretrained Transformer classifiers."""

from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from papersentry.data.schema import words
from papersentry.models.examples import Example
from papersentry.utils.paths import local


def vocabulary(examples: list[Example], size: int = 30000) -> dict[str, int]:
    counts = Counter(token for row in examples for token in words(row.text))
    ordered = sorted(counts, key=lambda token: (-counts[token], token))
    return {token: i + 2 for i, token in enumerate(ordered[:size - 2])}


class ContextBiLSTM(nn.Module):
    """Share sentence encoder weights across the target and adjacent sentences."""

    def __init__(self, vocab_size: int, classes: int, embedding: int = 96, hidden: int = 64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding, padding_idx=0)
        self.encoder = nn.LSTM(embedding, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(hidden * 6 + 1, classes))

    def forward(self, tokens: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
        batch, context, width = tokens.shape
        flat = tokens.reshape(batch * context, width)
        lengths = flat.ne(0).sum(dim=1)
        packed = pack_padded_sequence(
            self.embedding(flat), lengths.clamp_min(1).cpu(), batch_first=True, enforce_sorted=False,
        )
        _, (hidden, _) = self.encoder(packed)
        pooled = torch.cat((hidden[0], hidden[1]), dim=-1) * lengths.ne(0).unsqueeze(1)
        return self.head(torch.cat((pooled.reshape(batch, -1), position.reshape(batch, 1)), dim=1))


class Collator:
    def __init__(self, kind: str, max_length: int, contextual: bool, vocab=None, tokenizer=None):
        self.kind = kind
        self.max_length = max_length
        self.contextual = contextual
        self.vocab = vocab
        self.tokenizer = tokenizer

    def __call__(self, rows: list[Example]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        labels = torch.tensor([row.label for row in rows], dtype=torch.long)
        if self.kind == "bilstm":
            triples = [(r.text, r.previous if self.contextual else "", r.following if self.contextual else "")
                       for r in rows]
            encoded = [[[self.vocab.get(w, 1) for w in words(text)[:self.max_length]]
                        for text in triple] for triple in triples]
            width = max(1, max(len(sequence) for triple in encoded for sequence in triple))
            tokens = [[sequence + [0] * (width - len(sequence)) for sequence in triple] for triple in encoded]
            return {"tokens": torch.tensor(tokens, dtype=torch.long),
                    "position": torch.tensor([r.position if self.contextual else 0.0 for r in rows])}, labels
        first = [r.text for r in rows]
        if self.kind == "roles" and self.contextual:
            # Explicit previous/next slots mark abstract boundaries without borrowing labels.
            pair = [f"{r.previous or '[EMPTY]'} [SEP] {r.following or '[EMPTY]'}" for r in rows]
        elif self.kind != "roles":
            pair = [r.pair for r in rows]
        else:
            pair = None
        return dict(self.tokenizer(
            first, text_pair=pair, padding=True, truncation=True, max_length=self.max_length,
            return_tensors="pt",
        )), labels


def build_model(spec: dict, scientific_path: str) -> tuple[nn.Module, Collator]:
    kind, classes = spec["kind"], spec["classes"]
    tokenizer = None
    if kind == "bilstm":
        model = ContextBiLSTM(len(spec["vocab"]) + 2, classes)
    else:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        path = local(scientific_path)
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        model = AutoModelForSequenceClassification.from_pretrained(
            path, num_labels=classes, local_files_only=True, trust_remote_code=False,
        )
    return model, Collator(kind, spec["max_length"], spec["contextual"], spec.get("vocab"), tokenizer)


def forward(model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    result = model(**batch)
    return result if isinstance(result, torch.Tensor) else result.logits


class NeuralPredictor:
    def __init__(self, model: nn.Module, collator: Collator, device: torch.device,
                 batch: int, temperature: float = 1.0):
        self.model = model.to(device).eval()
        self.collator = collator
        self.device = device
        self.batch = batch
        self.temperature = temperature

    @torch.inference_mode()
    def logits(self, rows: list[Example]) -> np.ndarray:
        values = []
        for i in range(0, len(rows), self.batch):
            batch, _ = self.collator(rows[i:i + self.batch])
            values.append(forward(self.model, {k: v.to(self.device) for k, v in batch.items()}).cpu().numpy())
        if not values:
            raise ValueError("Neural inference requires at least one example")
        return np.concatenate(values)

    def probabilities(self, rows: list[Example]) -> np.ndarray:
        from scipy.special import softmax

        return softmax(self.logits(rows) / self.temperature, axis=1)

    @property
    def parameters(self) -> int:
        return sum(param.numel() for param in self.model.parameters())


def device_for() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
