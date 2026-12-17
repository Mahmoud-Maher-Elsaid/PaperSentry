import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

from papersentry.models.examples import Example
from papersentry.models.neural import NeuralPredictor, build_model
from papersentry.retrieval.index import DenseIndex


def test_local_transformer_role_pair_and_dense_shapes(tmp_path):
    """Exercise offline loading and caches using a tiny random CPU-only fixture."""
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "alpha", "beta", "evidence", "trial"]
    base = Tokenizer(models.WordPiece(dict(zip(words, range(len(words)), strict=True)), unk_token="[UNK]"))
    base.pre_tokenizer = pre_tokenizers.Whitespace()
    base.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    tk = PreTrainedTokenizerFast(
        tokenizer_object=base, unk_token="[UNK]", sep_token="[SEP]", pad_token="[PAD]", cls_token="[CLS]",
        mask_token="[MASK]", model_input_names=["input_ids", "token_type_ids", "attention_mask"],
    )
    model_folder = tmp_path / "bert"
    tk.save_pretrained(model_folder)
    BertModel(BertConfig(vocab_size=len(words), hidden_size=12, num_hidden_layers=1,
                         num_attention_heads=2, intermediate_size=16, max_position_embeddings=32),
              ).save_pretrained(model_folder)
    cpu = torch.device("cpu")
    pairs = [Example("alpha trial", 1, "1", "beta evidence"), Example("beta", 0, "2", "alpha")]
    for kind, classes in (("roles", 5), ("verification", 3), ("ranking", 2)):
        spec = {"kind": kind, "classes": classes, "max_length": 16, "contextual": kind == "roles"}
        model, collator = build_model(spec, str(model_folder))
        p = NeuralPredictor(model, collator, cpu, 2).probabilities(pairs)
        assert p.shape == (2, classes)
        np.testing.assert_allclose(p.sum(axis=1), [1, 1], rtol=1e-6)
    texts = {9: "alpha trial", 10: "beta evidence"}
    dense = DenseIndex(texts, str(model_folder), cpu, tmp_path, "tiny fixture", 2)
    assert dense.vectors.shape == (2, 12)
    assert dense.search("alpha trial", 1)[0].doc_id == 9
    cached = DenseIndex(texts, str(model_folder), cpu, tmp_path, "tiny fixture", 2)
    np.testing.assert_allclose(dense.vectors, cached.vectors)
