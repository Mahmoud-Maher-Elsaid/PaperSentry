"""Runtime configuration, reproducible seeds, and local model asset resolution."""

import os
import platform
import random

from papersentry.utils.paths import local, read_json, sha256, write_json

ASSETS = {
    "scientific": "allenai/scibert_scivocab_uncased",
    "dense": "sentence-transformers/all-MiniLM-L6-v2",
}


def config_for(profile: str) -> dict:
    config = read_json(local("configs", "profiles.json"))[profile]
    return config


def seed_all(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def hardware() -> dict:
    import torch

    cuda = torch.cuda.is_available()
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "torch_version": torch.__version__, "torch_cuda_build": torch.version.cuda,
        "cpu_threads": os.cpu_count(), "cuda": cuda,
        "gpus": [{"name": torch.cuda.get_device_name(i),
                  "vram_bytes": torch.cuda.get_device_properties(i).total_memory}
                 for i in range(torch.cuda.device_count())] if cuda else [],
        "bf16": bool(cuda and torch.cuda.is_bf16_supported()),
    }


def fetch_assets() -> dict:
    """Resolve and attest immutable local snapshots. Invoke only from setup."""
    from huggingface_hub import HfApi, snapshot_download

    if local("models", "assets.json").is_file():
        return assets(verify=True)
    manifest = {}
    for key, repo in ASSETS.items():
        info = HfApi().model_info(repo, token=False)
        available = {item.rfilename for item in info.siblings}
        weights = "model.safetensors" if "model.safetensors" in available else "pytorch_model.bin"
        wanted = ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                  "vocab.txt", weights]
        path = local(snapshot_download(
            repo_id=repo, revision=info.sha, cache_dir=local(".cache", "hf", "hub"),
            allow_patterns=wanted, token=False,
        ))
        files = {name: sha256(local(path, name)) for name in wanted if (path / name).is_file()}
        if weights not in files or "config.json" not in files or not ({"tokenizer.json", "vocab.txt"} & files.keys()):
            raise ValueError(f"Incomplete snapshot: {repo}")
        manifest[key] = {"repository": repo, "revision": info.sha,
                         "path": path.relative_to(local()).as_posix(), "files": files}
    write_json(local("models", "assets.json"), manifest)
    return manifest


def assets(verify: bool = False) -> dict:
    path = local("models", "assets.json")
    if not path.is_file():
        raise FileNotFoundError("Model assets are missing. Run scripts/setup.ps1 as the operator.")
    manifest = read_json(path)
    if manifest.keys() != ASSETS.keys():
        raise ValueError("Asset manifest must contain both scientific and dense snapshots")
    for key, item in manifest.items():
        if item["repository"] != ASSETS[key]:
            raise ValueError(f"Unexpected model repository for {key}")
        model = local(item["path"])
        for name, digest in item["files"].items():
            target = local(model, name)
            if not target.is_file() or (verify and sha256(target) != digest):
                raise ValueError(f"Missing or modified model asset: {target}")
    return manifest
