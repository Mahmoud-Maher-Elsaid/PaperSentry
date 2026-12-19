"""Integrated Gradients for the joint verifier's label decision (V2's adaptive Gauss-Legendre quadrature with
completeness and stability gates). Baseline: [PAD] embeddings for content tokens; [CLS]/[SEP] kept."""

import torch
from papersentry_v2.attribution import integrate

from papersentry.data.schema import LABELS


def explain(model, tokenizer, encoded, target: str, device) -> dict:
    model = model.float().eval()
    ids = torch.tensor([encoded.input_ids], device=device)
    types = torch.tensor([encoded.token_type_ids], device=device)
    mask = torch.ones_like(ids)
    embed = model.encoder.get_input_embeddings()
    actual = embed(ids).detach()[0]
    special = torch.tensor([t in (tokenizer.cls_token_id, tokenizer.sep_token_id) for t in encoded.input_ids],
                           device=device)
    pad = embed(torch.tensor([tokenizer.pad_token_id], device=device)).detach()[0]
    baseline = torch.where(special.unsqueeze(-1), actual, pad.expand_as(actual))
    cls = LABELS.index(target)

    def score(x):
        states = model.encoder(inputs_embeds=x.unsqueeze(0), attention_mask=mask, token_type_ids=types).last_hidden_state
        return model.label_head(states[:, 0])[0, cls]

    import os

    maximum = int(os.environ.get("FINAL_JRV_IG_MAX", "128"))
    result = integrate(score, baseline, actual, start=min(16, maximum), maximum=maximum)
    tokens = tokenizer.convert_ids_to_tokens(encoded.input_ids)
    attribution = None if result["attribution"] is None else result["attribution"].sum(-1).cpu().tolist()
    return {"target": target, "tokens": tokens, "attribution": attribution, "status": result["status"],
            "converged": result["converged"], "diagnostics": result["diagnostics"]}
