"""Input construction: [CLS] claim [SEP] title [SEP] s1 [SEP] ... sn [SEP], with each sentence's closing [SEP] index.

Long abstracts are never cut mid-sentence and never lose sentences: an abstract that does not fit max_len is split
into consecutive sentence-aligned windows (each re-reads the claim and title). Only a single sentence longer than a
whole window is truncated (counted). Rationale targets are aligned with each window's sentences via its offset.
"""

from dataclasses import dataclass, field

from papersentry.data.schema import LABELS

LABEL_INDEX = {name: i for i, name in enumerate(LABELS)}      # NEI=0, SUPPORT=1, CONTRADICT=2
SCIFACT_ALIASES = {"SUPPORT": "SUPPORT", "SUPPORTS": "SUPPORT", "CONTRADICT": "CONTRADICT",
                   "REFUTES": "CONTRADICT", "NOT_ENOUGH_INFO": "NEI", "NEI": "NEI"}


def label_id(name: str) -> int:
    return LABEL_INDEX[SCIFACT_ALIASES[name.upper()]]


@dataclass
class Pair:
    claim_id: int
    doc: int
    label: int                    # 0 NEI, 1 SUPPORT, 2 CONTRADICT
    kind: str                     # gold | judged_nei | mined_nei | eval
    rationale: list = field(default_factory=list)   # gold rationale sentence indices (full abstract indexing)


@dataclass
class Encoded:
    input_ids: list
    token_type_ids: list
    sep_index: list               # closing [SEP] of each kept sentence
    kept: int                     # number of sentences in this window
    total: int                    # sentences in the abstract
    first_truncated: bool = False
    offset: int = 0               # abstract index of the window's first sentence


class Encoder:
    def __init__(self, tokenizer, max_len: int, claim_max: int = 64, title_max: int = 48):
        self.tok = tokenizer
        self.max_len = max_len
        self.claim_max = claim_max
        self.title_max = title_max
        self.cache: dict = {}

    def _ids(self, text: str) -> list:
        if text not in self.cache:
            self.cache[text] = self.tok(text, add_special_tokens=False)["input_ids"]
        return self.cache[text]

    def windows(self, claim: str, title: str, sentences: list[str]) -> list[Encoded]:
        out, start = [], 0
        while True:
            e = self.encode(claim, title, sentences, start)
            out.append(e)
            start += e.kept
            if start >= len(sentences) or e.kept == 0:
                return out

    def encode(self, claim: str, title: str, sentences: list[str], start: int = 0) -> Encoded:
        cls, sep = self.tok.cls_token_id, self.tok.sep_token_id
        head = [cls, *self._ids(claim)[:self.claim_max], sep]
        ids = head + self._ids(title)[:self.title_max] + [sep]
        types = [0] * len(head) + [1] * (len(ids) - len(head))
        seps, first_truncated = [], False
        for i, sentence in enumerate(sentences[start:]):
            piece = self._ids(sentence)
            room = self.max_len - len(ids) - 1
            if len(piece) > room:
                if i == 0 and room > 0:
                    piece, first_truncated = piece[:room], True
                else:
                    break
            ids += [*piece, sep]
            types += [1] * (len(piece) + 1)
            seps.append(len(ids) - 1)
        return Encoded(ids, types, seps, len(seps), len(sentences), first_truncated, start)


def gold_index(row: dict) -> dict[int, dict]:
    """doc -> {"label": int, "sentences": set} for a claim's evidence abstracts (one label per abstract)."""
    out = {}
    for doc, rationales in row["evidence"].items():
        labels = {r["label"] for r in rationales}
        if len(labels) != 1:
            raise ValueError("A gold abstract must carry a single label.")
        out[int(doc)] = {"label": label_id(labels.pop()),
                         "sentences": sorted({i for r in rationales for i in r["sentences"]})}
    return out


def fixed_pairs(rows: list[dict]) -> list[Pair]:
    """Gold evidence pairs and annotated (judged) NEI pairs: cited abstracts annotators found without evidence."""
    pairs = []
    for row in rows:
        gold = gold_index(row)
        for doc, item in sorted(gold.items()):
            pairs.append(Pair(row["id"], doc, item["label"], "gold", item["sentences"]))
        for doc in sorted(set(row["cited_doc_ids"]) - set(gold)):
            pairs.append(Pair(row["id"], doc, LABEL_INDEX["NEI"], "judged_nei", []))
    return pairs


def eval_label(row: dict, doc: int) -> int:
    """Metric-aligned label of a retrieved pair: the gold label if the abstract is evidence, otherwise NEI."""
    gold = gold_index(row)
    return gold[doc]["label"] if doc in gold else LABEL_INDEX["NEI"]




def window_label(gold: dict, doc: int, offset: int, kept: int) -> int:
    """D-041 window label without smoothing: the abstract's label if the window holds a gold rationale sentence of an
    evidence abstract, otherwise NEI."""
    item = gold.get(doc)
    if item and any(offset <= i < offset + kept for i in item["sentences"]):
        return item["label"]
    return LABEL_INDEX["NEI"]
