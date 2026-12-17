"""Sparse text and text-pair logistic baselines with train-only feature fitting."""

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from papersentry.models.examples import Example


class LogisticBaseline:
    def __init__(self, paired: bool, seed: int, classes: int):
        self.paired = paired
        self.classes = classes
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, max_features=80000, sublinear_tf=True, dtype=np.float64,
        )
        self.estimator = LogisticRegression(max_iter=300, random_state=seed)

    def _features(self, rows: list[Example]):
        claim = self.vectorizer.transform([row.text for row in rows])
        if not self.paired:
            return claim
        evidence = self.vectorizer.transform([row.pair for row in rows])
        return hstack((claim, evidence, claim.multiply(evidence), abs(claim - evidence)), format="csr")

    def fit(self, rows: list[Example]) -> None:
        text = [row.text for row in rows]
        if self.paired:
            text.extend(row.pair for row in rows)
        self.vectorizer.fit(text)
        self.estimator.fit(self._features(rows), [row.label for row in rows])

    def probabilities(self, rows: list[Example]) -> np.ndarray:
        if not rows:
            return np.empty((0, self.classes))
        output = np.zeros((len(rows), self.classes))
        output[:, self.estimator.classes_] = self.estimator.predict_proba(self._features(rows))
        return output

    @property
    def parameters(self) -> int:
        return self.estimator.coef_.size + self.estimator.intercept_.size
