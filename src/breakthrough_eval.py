"""Linear-gain list metrics and paired query-cluster uncertainty on train days."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.breakthrough_data import CandidateLists


CUTOFF = 10
DISCOUNT = 1.0 / np.log2(np.arange(2, CUTOFF + 2))
CUMULATIVE_DISCOUNT = np.r_[0.0, DISCOUNT.cumsum()]
METRICS = {
    "ndcg10": ("ndcg10", "active"),
    "zero_active_fraction": ("zero_active", "active"),
    "recall10_macro": ("recall10", "active"),
    "top1_hit_rate": ("top1_hit", "active"),
    "single_miss_recovered_fraction": ("single_miss_recovered", "champion_single_miss"),
    "single_hit_lost_fraction": ("single_hit_lost", "champion_single_hit"),
    "top10_changed_fraction": ("top10_changed", "all"),
    "top10_active_changed_fraction": ("top10_changed", "active"),
    "top10_membership_changed_fraction": ("top10_membership_changed", "all"),
    "mean_top10_insertions": ("top10_insertions", "all"),
    "outsider_hit1_on_single_misses": ("outsider_hit1", "champion_single_miss"),
}


@dataclass(frozen=True)
class RankedLists:
    top: np.ndarray
    outsider: np.ndarray | None = None


class RankingEvaluator:
    def __init__(self, lists: CandidateLists, targets: np.ndarray):
        self.lists = lists
        self.target = np.asarray(targets)
        if self.target.shape != (len(lists.rows),) or not np.isin(self.target, (0, 1, 3)).all():
            raise ValueError("Expected one target from {0, 1, 3} per train candidate")
        if lists.champion is None:
            raise ValueError("Evaluation requires frozen champion OOF scores")

        self.counts = np.add.reduceat((self.target > 0).astype(np.int32), lists.starts)
        contacts = np.add.reduceat((self.target == 3).astype(np.int32), lists.starts)
        self.active = self.counts > 0
        self.idcg = (CUMULATIVE_DISCOUNT[np.minimum(CUTOFF, self.counts)]
                     + 2 * CUMULATIVE_DISCOUNT[np.minimum(CUTOFF, contacts)])
        champion_order = lists.order(lists.champion)
        self.champion_rank = np.empty(len(self.target), dtype=np.int32)
        self.champion_rank[champion_order] = lists.position + 1
        top = self._top(champion_order)
        outsider = np.where(lists.sizes > CUTOFF, champion_order[lists.starts + np.minimum(CUTOFF, lists.sizes - 1)], -1)
        self.champion = RankedLists(top, outsider)
        self.champion_single_hit = (self.counts == 1) & np.any(self._targets(top) > 0, axis=1)
        self.champion_single_miss = (self.counts == 1) & ~self.champion_single_hit

    def _top(self, order: np.ndarray) -> np.ndarray:
        lists = self.lists
        positions = np.arange(CUTOFF)
        addresses = lists.starts[:, None] + np.minimum(positions, lists.sizes[:, None] - 1)
        return np.where(positions < lists.sizes[:, None], order[addresses], -1)

    def _targets(self, indexes: np.ndarray) -> np.ndarray:
        return np.where(indexes >= 0, self.target[np.maximum(indexes, 0)], 0)

    def _outsider(self, order: np.ndarray) -> np.ndarray:
        """First candidate ranked by the method among all champion rank > 10 rows."""
        lists = self.lists
        positions = np.arange(len(order))
        outsider_positions = np.where(self.champion_rank[order] > CUTOFF, positions, len(order))
        first = np.minimum.reduceat(outsider_positions, lists.starts)
        return np.where(first < len(order), order[np.minimum(first, len(order) - 1)], -1)

    def rank_scores(self, scores: np.ndarray, *, outsider_scores: np.ndarray | None = None,
                    incumbent_ties: bool = False) -> RankedLists:
        tie = self.champion_rank if incumbent_ties else None
        order = self.lists.order(scores, tie_rank=tie)
        outside_order = order if outsider_scores is None else self.lists.order(outsider_scores, tie_rank=tie)
        return RankedLists(self._top(order), self._outsider(outside_order))

    def outsider_choice(self, scores: np.ndarray) -> np.ndarray:
        return self._outsider(self.lists.order(scores))

    def evaluate(self, ranking: RankedLists | None = None) -> pd.DataFrame:
        if ranking is None:
            ranking = self.champion
        lists = self.lists
        top = np.asarray(ranking.top)
        n = len(lists.sizes)
        if top.shape != (n, CUTOFF) or not np.issubdtype(top.dtype, np.integer):
            raise ValueError("Expected a search-by-10 matrix of candidate row indices")
        actual = np.arange(CUTOFF) < lists.sizes[:, None]
        if (top[~actual] != -1).any() or (top[actual] < 0).any() or (top[actual] >= len(self.target)).any():
            raise ValueError("Top-10 indices or padding differ from the complete candidate lists")
        if not np.array_equal(lists.group[top[actual]], np.broadcast_to(np.arange(n)[:, None], top.shape)[actual]):
            raise ValueError("A top-10 candidate belongs to a different search")
        ordered_top = np.sort(top, axis=1)
        if ((ordered_top[:, 1:] >= 0) & (ordered_top[:, 1:] == ordered_top[:, :-1])).any():
            raise ValueError("Duplicate candidate in a top-10 list")

        outsider = ranking.outsider
        if outsider is None:
            outside_hit = np.full(n, np.nan)
        else:
            outsider = np.asarray(outsider)
            if (outsider.shape != (n,) or not np.issubdtype(outsider.dtype, np.integer)
                    or (outsider < -1).any() or (outsider >= len(self.target)).any()):
                raise ValueError("Expected one valid outsider row index or -1 per search")
            proposed = outsider >= 0
            if (not np.array_equal(lists.group[outsider[proposed]], np.flatnonzero(proposed))
                    or (self.champion_rank[outsider[proposed]] <= CUTOFF).any()):
                raise ValueError("Outsider nominations must be outside the current search's champion top-10")
            outside_hit = self._targets(outsider) > 0

        targets = self._targets(top)
        hits = (targets > 0).sum(axis=1)
        insertions = ((self.champion_rank[np.maximum(top, 0)] > CUTOFF) & actual).sum(axis=1)
        return pd.DataFrame({
            "day": lists.day,
            "search_id": lists.searches,
            "query_cluster": lists.queries,
            "active": self.active,
            "positive_count": self.counts,
            "champion_single_miss": self.champion_single_miss,
            "champion_single_hit": self.champion_single_hit,
            "ndcg10": np.divide(targets @ DISCOUNT, self.idcg, out=np.full(n, np.nan), where=self.active),
            "zero_active": self.active & (hits == 0),
            "recall10": np.divide(hits, self.counts, out=np.full(n, np.nan), where=self.active),
            "top1_hit": targets[:, 0] > 0,
            "single_miss_recovered": self.champion_single_miss & (hits > 0),
            "single_hit_lost": self.champion_single_hit & (hits == 0),
            "top10_changed": np.any(top != self.champion.top, axis=1),
            "top10_membership_changed": insertions > 0,
            "top10_insertions": insertions,
            "outsider_hit1": outside_hit,
        })


def scope(frame: pd.DataFrame, column: str) -> np.ndarray:
    return np.ones(len(frame), dtype=bool) if column == "all" else frame[column].to_numpy(dtype=bool)


def summarize(frame: pd.DataFrame) -> dict:
    summary = {"searches": len(frame), "query_clusters": frame["query_cluster"].nunique()}
    for column in ("active", "champion_single_miss", "champion_single_hit", "single_miss_recovered", "single_hit_lost",
                   "top10_changed", "top10_membership_changed", "top10_insertions"):
        summary[column] = int(frame[column].sum())
    for name, (value, eligible) in METRICS.items():
        series = frame.loc[scope(frame, eligible), value]
        summary[name] = float(series.mean()) if len(series) and series.notna().all() else None
    return summary


def paired_intervals(candidate: pd.DataFrame, reference: pd.DataFrame, *, metrics=tuple(METRICS),
                     seed: int = 20261213, resamples: int = 3000) -> pd.DataFrame:
    """Resample whole query clusters, retaining list weights and pairing all metrics."""
    left, right = candidate.reset_index(drop=True), reference.reset_index(drop=True)
    keys = ["day", "search_id", "query_cluster"]
    if not left[keys].equals(right[keys]) or left.duplicated(["day", "search_id"]).any():
        raise ValueError("Paired comparison requires the same unique, ordered searches and clusters")
    if resamples < 1:
        raise ValueError("Expected at least one bootstrap resample")
    if not metrics:
        raise ValueError("Expected at least one metric for paired intervals")
    eligible = np.logical_or.reduce([scope(left, METRICS[name][1]) for name in metrics])
    left, right = left.loc[eligible], right.loc[eligible]
    clusters, unique = pd.factorize(left["query_cluster"], sort=False)
    if (clusters < 0).any():
        raise ValueError("Missing query cluster")
    k = len(metrics)
    totals = np.zeros((len(unique), k), dtype=np.float64)
    counts = np.zeros_like(totals)
    estimates = []
    for index, name in enumerate(metrics):
        value, eligible = METRICS[name]
        indicated = scope(left, eligible)
        if not np.array_equal(indicated, scope(right, eligible)):
            raise ValueError(f"Paired comparison eligibility differs for {name}")
        lhs = left.loc[indicated, value].to_numpy(dtype=np.float64)
        rhs = right.loc[indicated, value].to_numpy(dtype=np.float64)
        selected = clusters[indicated]
        complete = len(lhs) and np.isfinite(lhs).all() and np.isfinite(rhs).all()
        if complete:
            delta = lhs - rhs
            counts[:, index] = np.bincount(selected, minlength=len(unique))
            totals[:, index] = np.bincount(selected, weights=delta, minlength=len(unique))
        estimates.append({"metric": name, "searches": len(lhs), "query_clusters": len(np.unique(selected)),
                          "estimate": float(delta.mean()) if complete else None})

    quantiles = np.full((4, k), np.nan)
    if len(unique):
        rng = np.random.default_rng(seed)
        simulated = np.full((resamples, k), np.nan)
        n = len(unique)
        for start in range(0, resamples, 32):
            size = min(32, resamples - start)
            draws = rng.integers(0, n, size=(size, n))
            weights = np.bincount((draws + np.arange(size)[:, None] * n).ravel(), minlength=size * n)
            weights = weights.reshape(size, n).astype(np.float64)
            denom = weights @ counts
            np.divide(weights @ totals, denom, out=simulated[start:start + size], where=denom > 0)
        for index in np.flatnonzero(counts.sum(axis=0)):
            quantiles[:, index] = np.nanpercentile(simulated[:, index], [2.5, 97.5, 5 / 6, 100 - 5 / 6])
    result = pd.DataFrame(estimates)
    result["query_low_95"], result["query_high_95"], result["query_low_98_3333"], result["query_high_98_3333"] = quantiles
    return result
