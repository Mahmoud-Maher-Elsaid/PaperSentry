"""Logit attributions and controlled token deletion for Transformer cross-encoders."""

import random

import torch


def explain(predictor, example, steps: int = 24, seed: int = 231000814, random_trials: int = 8) -> dict:
    """Compare trapezoidal Integrated Gradients, individual occlusion and random deletion."""
    if steps < 2 or random_trials < 1:
        raise ValueError("Attribution requires multiple integration steps and random control trials")
    model = predictor.model.eval()
    tokenizer = predictor.collator.tokenizer
    batch, _ = predictor.collator([example])
    batch = {name: value.to(predictor.device) for name, value in batch.items()}
    ids = batch.pop("input_ids")
    token_list = tokenizer.convert_ids_to_tokens(ids[0].tolist())
    special = set(tokenizer.all_special_ids)
    positions = [i for i, token in enumerate(ids[0].tolist()) if token not in special]
    if tokenizer.mask_token_id is None or not positions:
        raise ValueError("Attribution requires a mask token and at least one nonspecial token")
    full = model.get_input_embeddings()(ids).detach()
    base_ids = ids.clone()
    base_ids[:, positions] = tokenizer.mask_token_id
    baseline = model.get_input_embeddings()(base_ids).detach()
    delta = full - baseline

    def score(inputs):
        return model(inputs_embeds=inputs, **batch).logits[0, target]

    with torch.no_grad():
        logits = model(inputs_embeds=full, **batch).logits[0]
        target = int(logits.argmax().item())
        initial = float(logits[target])
        base_score = float(score(baseline))
    gradient = torch.zeros_like(full)
    with torch.enable_grad():
        for i in range(steps + 1):
            point = (baseline + i / steps * delta).requires_grad_(True)
            derivative, = torch.autograd.grad(score(point), point)
            gradient += derivative * (0.5 if i in {0, steps} else 1.0)
    attribution = (gradient / steps * delta).sum(dim=-1)[0].detach().cpu()

    @torch.no_grad()
    def masking_drop(indices: list[int]) -> float:
        masked = full.clone()
        masked[:, indices] = baseline[:, indices]
        return initial - float(score(masked))

    rng = random.Random(seed)
    k = min(8, max(1, len(positions) // 5))
    best = sorted(positions, key=lambda i: (-float(attribution[i]), i))[:k]
    occlusion = {i: masking_drop([i]) for i in positions}
    occlusion_best = sorted(positions, key=lambda i: (-occlusion[i], i))[:k]
    controls = [masking_drop(rng.sample(positions, k)) for _ in range(random_trials)]
    segments = batch.get("token_type_ids")
    return {
        "target_index": target, "target_logit": initial, "baseline_logit": base_score,
        "completeness_residual": initial - base_score - float(attribution.sum()),
        "integration_steps": steps, "baseline": "mask nonspecial input tokens",
        "deletion_count": k, "ig_deletion_logit_drop": masking_drop(best),
        "occlusion_deletion_logit_drop": masking_drop(occlusion_best),
        "random_deletion_drops": controls,
        "random_mean_logit_drop": sum(controls) / len(controls),
        "tokens": [{"index": i, "token": token_list[i],
                    "segment": int(segments[0, i]) if segments is not None else None,
                    "integrated_gradients": float(attribution[i]), "occlusion": occlusion[i]} for i in positions],
    }
