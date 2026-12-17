"""Count special-token edge cases in all internal validation explanation inputs (numbers only).

Usage: .venv/Scripts/python.exe v2/audit/scripts/ig_tokens.py [run-name]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ig_diagnose as d  # noqa: E402, I001  (sets cache paths and sys.path first)

from papersentry_v2.training import model_for  # noqa: E402


def main():
    _, collator = model_for("verifier", d.MANIFEST["config"], d.MANIFEST["assets"])
    tokenizer = collator.tokenizer
    documents = d._corpus(d.MANIFEST)
    rows = [r for r in d._rows(d.MANIFEST, "scifact_validation") if r["evidence"]]
    unk = truncated = with_unk = 0
    lengths = []
    for row in rows:
        doc = min(map(int, row["evidence"]))
        example = d.Example(row["claim"], 0, str(row["id"]),
                            pair=d.evidence_span(documents[doc], row["evidence"][str(doc)][0]["sentences"]))
        ids = collator([example])[0]["input_ids"][0].tolist()
        lengths.append(len(ids))
        count = ids.count(tokenizer.unk_token_id)
        unk += count
        with_unk += count > 0
        truncated += len(ids) >= collator.max_length
    print(json.dumps({"claims": len(rows), "max_length": collator.max_length, "truncated_inputs": truncated,
                      "inputs_with_unk": with_unk, "unk_tokens": unk, "special_ids": tokenizer.all_special_ids,
                      "median_length": sorted(lengths)[len(lengths) // 2], "max_observed_length": max(lengths)}))


if __name__ == "__main__":
    main()
