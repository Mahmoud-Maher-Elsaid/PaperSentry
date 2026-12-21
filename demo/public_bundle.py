"""Public-bundle mode for the FINAL_JRV demo (D-062): run the frozen model from a fresh public clone.

Without the local frozen run files (v3/runs/FINAL_JRV/..., git-ignored), the demo can use the verified public
bundle instead:
* the FINAL_JRV weights, tokenizer and calibration from the Hugging Face Hub at the pinned revision in
  models/PUBLIC_MODEL_MANIFEST.json (downloaded to models/final_jrv/);
* the off-the-shelf MiniLM retriever from its original Hub repository at its pinned revision (models/all-MiniLM-L6-v2/);
* the SciFact corpus from the official release (.cache/public/scifact/corpus.jsonl);
* BM25 and the dense corpus embeddings rebuilt locally on first use (.cache/public/index/).
Every file is checked against the SHA-256 in the manifest before use; a file that fails is deleted and refused.

PublicPipeline subclasses final_jrv.pipeline.Pipeline and replaces only __init__ (where files come from). verify(),
_windows(), explain(), final_jrv.train.infer and final_jrv.decide.aggregate_abstract are the unchanged repository
code, so decisions are made exactly as in evaluation. pipeline.py and its hash verification are not modified.
"""

import hashlib
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_MANIFEST = ROOT / "models" / "PUBLIC_MODEL_MANIFEST.json"
MODEL_DIR = ROOT / "models" / "final_jrv"
RETRIEVER_REL = "models/all-MiniLM-L6-v2"
DATA_DIR = ROOT / ".cache" / "public" / "scifact"
INDEX_REL = ".cache/public/index"
POOLING = "masked_mean_l2_at_256"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def manifest() -> dict:
    return json.loads(PUBLIC_MANIFEST.read_text(encoding="utf-8"))


def _problems(folder: Path, files: dict) -> list[str]:
    out = []
    for name, item in files.items():
        path = folder / name
        if not path.is_file():
            out.append(f"missing {path.relative_to(ROOT).as_posix()}")
        elif sha256(path) != (item["sha256"] if isinstance(item, dict) else item):
            out.append(f"SHA-256 mismatch {path.relative_to(ROOT).as_posix()}")
    return out


def status() -> dict:
    """What the public mode has on disk, verified against the manifest (no download)."""
    if not PUBLIC_MANIFEST.exists():
        return {"available": False, "problems": ["models/PUBLIC_MODEL_MANIFEST.json is missing"], "bytes": 0}
    m = manifest()
    problems = (_problems(MODEL_DIR, m["model"]["files"]) + _problems(ROOT / RETRIEVER_REL, m["retriever"]["files"])
                + _problems(DATA_DIR, {"corpus.jsonl": m["scifact"]["corpus_sha256"]}))
    size = (sum(f["bytes"] for f in m["model"]["files"].values()) + m["retriever"]["bytes"]
            + m["scifact"]["bytes"])
    return {"available": not problems, "problems": problems, "bytes": size, "repo_id": m["model"]["repo_id"],
            "revision": m["model"]["revision"]}


# ------------------------------------------------------------------------------------------------ downloads
def _hub_files(repo_id: str, revision: str, files: dict, folder: Path, log=print) -> None:
    """hf_hub_download each file at the pinned revision into folder (resumable), then verify its SHA-256."""
    from huggingface_hub import hf_hub_download

    folder.mkdir(parents=True, exist_ok=True)
    for name, item in files.items():
        digest = item["sha256"] if isinstance(item, dict) else item
        path = folder / name
        if path.is_file() and sha256(path) == digest:
            log(f"  ok (already verified) {name}")
            continue
        size = item.get("bytes") if isinstance(item, dict) else None
        log(f"  downloading {name}" + (f" ({size / 1e6:.1f} MB)" if size else ""))
        got = Path(hf_hub_download(repo_id, name, revision=revision, local_dir=str(folder)))
        if sha256(got) != digest:
            got.unlink(missing_ok=True)
            raise ValueError(f"SHA-256 mismatch for {repo_id}/{name} at {revision}: file deleted and refused")
        log(f"  verified {name} sha256 {digest[:12]}…")


def download_model(log=print) -> None:
    m = manifest()
    log(f"FINAL_JRV bundle {m['model']['repo_id']} @ {m['model']['revision']} -> models/final_jrv/")
    _hub_files(m["model"]["repo_id"], m["model"]["revision"], m["model"]["files"], MODEL_DIR, log)
    r = m["retriever"]
    log(f"Retriever {r['repo_id']} @ {r['revision']} -> {RETRIEVER_REL}/")
    _hub_files(r["repo_id"], r["revision"], r["files"], ROOT / RETRIEVER_REL, log)


def download_scifact(log=print) -> Path:
    """Official SciFact release -> verify the archive hash -> extract only data/corpus.jsonl -> verify it."""
    s = manifest()["scifact"]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    corpus = DATA_DIR / "corpus.jsonl"
    if corpus.is_file() and sha256(corpus) == s["corpus_sha256"]:
        log("  ok (already verified) corpus.jsonl")
        return corpus
    archive = DATA_DIR / "data.tar.gz"
    if not (archive.is_file() and sha256(archive) == s["sha256"]):
        log(f"  downloading {s['url']} ({s['bytes'] / 1e6:.1f} MB)")
        part = archive.with_suffix(".part")
        with urllib.request.urlopen(s["url"], timeout=120) as response, open(part, "wb") as out:
            shutil.copyfileobj(response, out)
        if sha256(part) != s["sha256"]:
            part.unlink(missing_ok=True)
            raise ValueError("The downloaded SciFact archive does not match the SHA-256 of the project's own copy; "
                             "refused (the official release may have changed).")
        part.replace(archive)
    with tarfile.open(archive, "r:gz") as tar:
        member = tar.getmember(s["member"])
        if not member.isfile():
            raise ValueError("Unexpected archive member type")
        part = corpus.with_suffix(".part")
        with tar.extractfile(member) as src, open(part, "wb") as out:
            shutil.copyfileobj(src, out)
    if sha256(part) != s["corpus_sha256"]:
        part.unlink(missing_ok=True)
        raise ValueError("Extracted corpus.jsonl does not match the expected SHA-256; refused.")
    part.replace(corpus)
    log(f"  verified corpus.jsonl sha256 {s['corpus_sha256'][:12]}…")
    return corpus


# ------------------------------------------------------------------------------------------------ inference
def documents() -> dict:
    from papersentry.data.schema import corpus

    return corpus(DATA_DIR / "corpus.jsonl")


def retriever(docs: dict, device_type: str = "cpu"):
    """Hybrid BM25 + MiniLM reciprocal-rank-fusion retriever over the corpus, built exactly as
    papersentry_v3.retrieval.hybrid (same classes, texts, pooling and batch), cached under .cache/public/index/."""
    import torch
    from papersentry_v3.paths import digest

    from papersentry.retrieval.index import BM25, DenseIndex, HybridIndex

    m = manifest()
    texts = {doc: " ".join([row["title"], *row["abstract"]]) for doc, row in docs.items()}
    signature = digest({"file": m["scifact"]["corpus_sha256"], "dense": {k: m["retriever"][k] for k in
                                                                         ("repo_id", "revision", "files")},
                        "pooling": POOLING})
    (ROOT / INDEX_REL).mkdir(parents=True, exist_ok=True)
    return HybridIndex(BM25(texts), DenseIndex(texts, RETRIEVER_REL, torch.device(device_type), INDEX_REL,
                                               signature, 64))


def load_verifier(device):
    """JointVerifier (final_jrv.model) with its encoder built from the bundle config, weights from model.safetensors
    (strict: every key present, none unexpected)."""
    from final_jrv.model import JointVerifier
    from safetensors.torch import load_file
    from torch import nn
    from transformers import AutoModel, BertConfig

    cfg = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))

    class BundleVerifier(JointVerifier):
        def __init__(self, encoder_config, dropout: float, rationale_head: bool = True):
            nn.Module.__init__(self)
            self.encoder = AutoModel.from_config(encoder_config)
            hidden = self.encoder.config.hidden_size
            self.drop = nn.Dropout(dropout)
            self.label_head = nn.Linear(hidden, 3)
            self.rationale_head = nn.Linear(hidden, 1) if rationale_head else None

    model = BundleVerifier(BertConfig.from_dict(cfg["encoder"]), cfg["heads"]["dropout"], True)
    model.load_state_dict(load_file(str(MODEL_DIR / "model.safetensors"), device="cpu"), strict=True)
    return model.to(device).eval()


def _pipeline_class():
    from final_jrv.pipeline import Pipeline

    class PublicPipeline(Pipeline):
        """Pipeline with files from the verified public bundle; every method except __init__ is inherited."""

        def __init__(self, device_name: str | None = None):
            import torch
            from final_jrv.data import Encoder
            from transformers import AutoTokenizer

            st = status()
            if not st["available"]:
                raise ValueError("Public bundle not verified: " + "; ".join(st["problems"]))
            m = manifest()
            cfg = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
            calib = json.loads((MODEL_DIR / "calibration.json").read_text(encoding="utf-8"))
            decision = {k: calib[k] for k in ("k", "tau_label", "tau_rat", "temperature")}
            if decision != m["decision"]:
                raise ValueError("calibration.json does not hold the frozen decision values")
            self.public = m
            self.manifest = {"files": {"weights": {"path": "models/final_jrv/model.safetensors",
                                                   "sha256": m["model"]["files"]["model.safetensors"]["sha256"]}},
                             "choice": {"tier": 1, "candidate": cfg["training"]["candidate"],
                                        "plan": cfg["training"]["plan"]},
                             "decision": decision}
            self.device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
            self.tier = 1
            self.decision = decision
            self.documents = documents()
            self.retriever = retriever(self.documents, self.device.type)
            self.tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
            inp = cfg["input"]
            self.encoder = Encoder(self.tokenizer, inp["max_len"], inp["claim_max_tokens"], inp["title_max_tokens"])
            self.has_rat = True
            self.model = load_verifier(self.device)

    return PublicPipeline


def public_pipeline(device_name: str | None = None):
    return _pipeline_class()(device_name)
