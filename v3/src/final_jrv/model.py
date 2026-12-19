"""JointVerifier: one SciBERT encoder, a label head on [CLS] and a rationale head on each sentence's closing [SEP]."""

import torch
from torch import nn


class JointVerifier(nn.Module):
    def __init__(self, encoder_path, dropout: float = 0.1, rationale_head: bool = True):
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(str(encoder_path), local_files_only=True, trust_remote_code=False)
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

    def head_parameters(self):
        heads = [self.label_head] + ([self.rationale_head] if self.rationale_head is not None else [])
        return [p for h in heads for p in h.parameters()]


def collate(batch: list, pad_id: int, device=None) -> dict:
    """batch: list of (Encoded, label, rationale targets, label smoothing, rationale weight, label weight, rule)."""
    width = max(len(e.input_ids) for e, *_ in batch)
    sents = max(1, max(len(e.sep_index) for e, *_ in batch))
    n = len(batch)
    ids = torch.full((n, width), pad_id, dtype=torch.long)
    types = torch.zeros((n, width), dtype=torch.long)
    mask = torch.zeros((n, width), dtype=torch.long)
    sep_index = torch.zeros((n, sents), dtype=torch.long)
    sep_mask = torch.zeros((n, sents), dtype=torch.bool)
    rat = torch.zeros((n, sents))
    for i, (e, _, targets, *_rest) in enumerate(batch):
        ids[i, :len(e.input_ids)] = torch.tensor(e.input_ids)
        types[i, :len(e.input_ids)] = torch.tensor(e.token_type_ids)
        mask[i, :len(e.input_ids)] = 1
        sep_index[i, :len(e.sep_index)] = torch.tensor(e.sep_index, dtype=torch.long)
        sep_mask[i, :len(e.sep_index)] = True
        rat[i, :len(targets)] = torch.tensor(targets, dtype=torch.float)
    out = {"input_ids": ids, "attention_mask": mask, "token_type_ids": types, "sep_index": sep_index,
           "sep_mask": sep_mask, "labels": torch.tensor([b[1] for b in batch], dtype=torch.long),
           "rationale": rat, "smoothing": torch.tensor([b[3] for b in batch], dtype=torch.float),
           "rationale_weight": torch.tensor([b[4] for b in batch], dtype=torch.float),
           "label_weight": torch.tensor([b[5] for b in batch], dtype=torch.float)}
    if device is not None:
        out = {k: v.to(device, non_blocking=True) for k, v in out.items()}
    return out
