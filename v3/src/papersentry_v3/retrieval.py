"""Frozen STANDARD hybrid retrieval (BM25 + MiniLM, reciprocal rank fusion) over the shared SciFact corpus (T0).

Retrieval uses no labels. The dense index cache lives in v3/.cache/index and is keyed by the corpus hash, the
MiniLM asset hashes and the pooling recipe, exactly as STANDARD builds it (experiment._index).
"""

from functools import lru_cache

from papersentry.retrieval.index import BM25, DenseIndex, HybridIndex
from papersentry.utils.paths import local as root_local
from papersentry.utils.paths import read_json, sha256
from papersentry_v3.paths import CORPUS, contained, digest


def index_signature() -> str:
    dense = read_json(root_local("models", "assets.json"))["dense"]
    return digest({"file": sha256(root_local(CORPUS)), "dense": dense, "pooling": "masked_mean_l2_at_256"})


@lru_cache(maxsize=1)
def hybrid(device_name: str = "cpu") -> HybridIndex:
    import torch

    from papersentry_v3.access import shared_corpus

    documents = shared_corpus()
    texts = {doc: " ".join([row["title"], *row["abstract"]]) for doc, row in documents.items()}
    dense = read_json(root_local("models", "assets.json"))["dense"]
    folder = contained(".cache", "index")
    folder.mkdir(parents=True, exist_ok=True)
    return HybridIndex(BM25(texts), DenseIndex(texts, dense["path"], torch.device(device_name), folder,
                                               index_signature(), 64))
