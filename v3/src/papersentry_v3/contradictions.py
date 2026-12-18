"""Transparent rule-based contradiction candidates. Never used for training without a completed manual audit.

Rules are deliberately simple so every candidate's provenance is obvious to the human auditor:
  negate_auxiliary  insert "not" after the first auxiliary or modal verb
  antonym           swap one directional term (increase<->decrease, higher<->lower, ...)
"""

import re

AUXILIARIES = ("is", "are", "was", "were", "has", "have", "had", "can", "could", "may", "might", "will",
               "would", "should", "does", "do", "did")
ANTONYMS = {
    "increase": "decrease", "increases": "decreases", "increased": "decreased", "increasing": "decreasing",
    "higher": "lower", "more": "less", "positively": "negatively", "positive": "negative",
    "promotes": "inhibits", "promote": "inhibit", "upregulates": "downregulates", "upregulated": "downregulated",
    "improves": "worsens", "improved": "worsened", "reduces": "increases", "reduced": "increased",
    "enhances": "suppresses", "activates": "inhibits", "elevated": "reduced", "beneficial": "harmful",
}
ANTONYMS |= {v: k for k, v in list(ANTONYMS.items()) if v not in ANTONYMS}
NEGATED = re.compile(r"\b(not|no|never|n't|cannot)\b", re.IGNORECASE)


def _match_case(source: str, target: str) -> str:
    return target.capitalize() if source[:1].isupper() else target


def candidates(claim: str) -> list[tuple[str, str]]:
    out = []
    if not NEGATED.search(claim):
        for match in re.finditer(r"\b(\w+)\b", claim):
            if match.group(1).lower() in AUXILIARIES:
                out.append(("negate_auxiliary", claim[:match.end()] + " not" + claim[match.end():]))
                break
    for match in re.finditer(r"\b(\w+)\b", claim):
        word = match.group(1)
        if word.lower() in ANTONYMS:
            swapped = _match_case(word, ANTONYMS[word.lower()])
            out.append(("antonym", claim[:match.start()] + swapped + claim[match.end():]))
            break
    return out
