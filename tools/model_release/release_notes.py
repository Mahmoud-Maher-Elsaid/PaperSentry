"""Generate the GitHub release notes for v1.1-portfolio from summary.json and the public model manifest (D-062).
Usage: python tools/model_release/release_notes.py <out.md>
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def f4(x: float) -> str:
    return f"{x:.4f}"


def notes() -> str:
    s = json.loads((ROOT / "v3/results/FINAL_JRV/final/summary.json").read_text(encoding="utf-8"))
    pm = json.loads((ROOT / "models/PUBLIC_MODEL_MANIFEST.json").read_text(encoding="utf-8"))
    h, m = s["headline"], pm["model"]
    e1cal = s["reserve"]["comparators"]["E1_CAL"]["ci95"]["abstract_label_only"]
    e1 = s["reserve"]["comparators"]["E1"]["ci95"]["abstract_label_only"]
    return f"""PaperSentry v1.1 is the portfolio release of a university NLP project on scientific claim verification and
sentence-role classification.

## The model is now published

The frozen final model, FINAL_JRV, is on the Hugging Face Hub: **[{m['repo_id']}]({m['url']})**, pinned to revision
`{m['revision']}`.
- It is a weights-only export of the frozen checkpoint: all 203 tensors are equal, and logits and decisions are
  bit-identical on 250 development claim-abstract pairs, on CPU and CUDA.
- **Licence:** CC BY-NC 4.0, with the SciBERT base model under Apache-2.0.
- **Records:** [model release rights](https://github.com/Mahmoud-Maher-Elsaid/PaperSentry/blob/v1.1-portfolio/docs/final/MODEL_RELEASE_RIGHTS.md) and
  [equivalence report](https://github.com/Mahmoud-Maher-Elsaid/PaperSentry/blob/v1.1-portfolio/docs/final/MODEL_EQUIVALENCE_REPORT.md).

The Streamlit demo now runs real inference from a fresh clone:

```
python scripts/download_model.py      # model (pinned revision) + MiniLM retriever, SHA-256 verified
python scripts/download_scifact.py    # official SciFact corpus, verified against the project's copy
python -m streamlit run demo/pages/1_FINAL_JRV.py
```

## Headline results (from summary.json, run {s['run_id']})

The sealed internal reserve has {s['reserve']['claims']} claims and was evaluated once after freezing. The metric is
abstract-level label-only F1 over the retrieved top-{s['final_model']['decision']['k']} abstracts, with 95%
group-bootstrap confidence intervals.

| System | F1 (95% CI) |
|---|---|
| **FINAL_JRV** (joint SciBERT verifier) | **{f4(h['reserve_f1'])}** ({f4(h['reserve_f1_ci_lo'])}–{f4(h['reserve_f1_ci_hi'])}); precision {f4(h['reserve_precision'])}, recall {f4(h['reserve_recall'])} |
| E1_CAL (earlier pipeline + calibrated abstention) | {f4(e1cal['point'])} ({f4(e1cal['ci95'][0])}–{f4(e1cal['ci95'][1])}) |
| E1 (earlier pipeline as frozen) | {f4(e1['point'])} ({f4(e1['ci95'][0])}–{f4(e1['ci95'][1])}) |

- **The cross-validation advantage over E1_CAL did not replicate on the reserve.**
  - In cross-validation: ΔF1 {f4(h['cv_delta_vs_e1_cal'])}, 95% CI {f4(h['cv_delta_vs_e1_cal_ci_lo'])} to
    {f4(h['cv_delta_vs_e1_cal_ci_hi'])}.
  - On the reserve: ΔF1 {f4(h['reserve_delta_vs_e1_cal'])}, 95% CI {f4(h['reserve_delta_vs_e1_cal_ci_lo'])} to
    {f4(h['reserve_delta_vs_e1_cal_ci_hi'])}.
- Against E1, the reserve ΔF1 is {f4(h['reserve_delta_vs_e1'])} (95% CI {f4(h['reserve_delta_vs_e1_ci_lo'])} to
  {f4(h['reserve_delta_vs_e1_ci_hi'])}). E1_CAL gains as much, so the gain is credited to calibrated abstention,
  not to the joint architecture.
- The numbers are not directly comparable with published SciFact results: they come from an internal reserve drawn
  from the official train split. The run used a single seed, and the official scorer was not available offline.

## What changed since v1.0-submission

- **Agentic supplement and PubMed highlight** (D-051, D-052).
- **Offline Interactive Evidence Voyage and the comprehensive final audit** (D-053 to D-058).
- **Release preparation** (D-059): dataset attribution and the commit identity.
- **Public release fixes** (D-060, D-061):
  - both SciFact licence statements, with S2ORC attribution;
  - fresh-clone honesty;
  - PubMed training-subset disclosure;
  - MIT licence, `CITATION.cff` and the code map.
- **This release** (D-062): the frozen model on the Hugging Face Hub; the verified download path; the demo's public
  mode, which reuses the unchanged pipeline code; and the equivalence proof.

No model was retrained, recalibrated or rescored. The sealed reserve was not accessed again. The fingerprint ledger
of frozen artifacts is unchanged.

## Attached files

- `PaperSentry_Final_Report.pdf`: the report.
- `PaperSentry_Final.ipynb` and `.html`: the executed final notebook.
- `PaperSentry_Agentic_Supplement.ipynb` and `.html`: the executed agentic supplement.
- `PaperSentry_Interactive_Evidence_Voyage.html`: the offline interactive explainer.

## Licences

- **Code:** MIT.
- **Published model:** CC BY-NC 4.0.
- **SciFact claims:** CC BY 4.0 per the upstream LICENSE.md; CC BY-NC 2.0 per the original release and the Hugging
  Face card.
- **Corpus abstracts:** from S2ORC, ODC-By 1.0.
- **PubMed 200k RCT:** no licence found upstream, and it is not redistributed.

See `THIRD_PARTY_NOTICES.md`.

## AI assistance

This project was built with AI assistance (Claude Code). Every reported number is produced by scripts from saved
artifacts.

Research prototype; not medical advice.
"""


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.write_text(notes(), encoding="utf-8", newline="\n")
    print(out)
