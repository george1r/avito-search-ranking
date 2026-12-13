"""Linear-gain macro NDCG for reusable evaluation on a fixed candidate set."""
import numpy as np


class RankingMetric:
    def __init__(self, search_id, item_id, target, k: int = 10):
        search, item = np.asarray(search_id), np.asarray(item_id)
        self.y = np.asarray(target)
        if k < 1 or len(item) != len(search) or len(self.y) != len(item):
            raise ValueError("Invalid cutoff or input lengths")
        if not np.isin(self.y, [0, 1, 3]).all():
            raise ValueError("Unexpected relevance")
        self.lex = np.lexsort((item, search))
        self.searches, self.starts, self.sizes = np.unique(
            search[self.lex], return_index=True, return_counts=True)
        self.group = np.repeat(np.arange(len(self.sizes)), self.sizes)
        self.position = np.arange(len(item)) - np.repeat(self.starts, self.sizes)
        self.discount = 1 / np.log2(np.arange(k) + 2.0)
        self.top = self.position < k
        cumulative = np.r_[0.0, self.discount.cumsum()]
        labels = self.y[self.lex]
        positive = np.bincount(self.group, weights=labels > 0, minlength=len(self.sizes)).astype(int)
        contact = np.bincount(self.group, weights=labels == 3, minlength=len(self.sizes)).astype(int)
        self.idcg = cumulative[np.minimum(positive, k)] + 2 * cumulative[np.minimum(contact, k)]

    def order(self, score):
        score = np.asarray(score, dtype=float)
        if score.shape != self.y.shape or not np.isfinite(score).all():
            raise ValueError("Expected one finite score per row")
        return self.lex[np.lexsort((-score[self.lex], self.group))]

    def by_group(self, score):
        ranked = self.order(score)[self.top]
        dcg = np.bincount(self.group[self.top],
                          weights=self.discount[self.position[self.top]] * self.y[ranked],
                          minlength=len(self.sizes))
        return np.divide(dcg, self.idcg, out=np.full(len(dcg), np.nan), where=self.idcg > 0)

    def __call__(self, score) -> float:
        values = self.by_group(score)
        return float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")
