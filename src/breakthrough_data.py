"""Read Avito labeled-day inputs and the frozen temporal champion replay."""

from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


KEY = ["search_id", "item_id"]
TRAIN_DAYS = (0, 1, 2, 3, 4)
OOF_DAYS = (2, 3, 4)
RAW_COLUMNS = (
    "pctr", "price", "item_age_days", "category", "location_id", "query", "title",
    "user_known", "user_history_present", "user_views_7d", "user_item_views_7d",
    "user_logcat_views_7d", "user_item_hours_since_view", "user_logcat_view_share_7d",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
)
CHAMPION_HASHES = {
    2: "b466ca566cea25433299d0ad52fa281947501bf00087808ce6feb001cad4245e",
    3: "12aa063923b60744e1de70f3619dabf90e0d985773ef7a5e23ea0a8494f6f43d",
    4: "58dbd407ae12f80763960c0aa7de193ba5605499ec4c54561df7f1c8a649d43b",
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def require_day(day: int) -> None:
    if isinstance(day, (bool, np.bool_)) or not isinstance(day, (int, np.integer)) or day not in TRAIN_DAYS:
        raise ValueError(f"Expected a labeled train day D0–D4, received {day!r}")


def mature_days(day: int) -> tuple[int, ...]:
    require_day(day)
    return tuple(fit for fit in TRAIN_DAYS if fit <= day - 2)


def normalize_query(values: pd.Series) -> pd.Series:
    """Match the query normalization used in the selective reranker evaluation."""
    return values.astype("string").fillna("").str.lower().str.strip().str.replace(r"\s+", " ", regex=True)


def sort_keys(data: pd.DataFrame, path: Path) -> pd.DataFrame:
    if data.empty or data[KEY].isna().any().any() or data.duplicated(KEY).any():
        raise ValueError(f"Empty, null, or duplicate candidate keys in {path}")
    return data.sort_values(KEY, ignore_index=True)


def verify_keys(actual: pd.DataFrame, expected: pd.DataFrame, path: Path) -> None:
    if len(actual) != len(expected) or any(
        not np.array_equal(actual[column].to_numpy(), expected[column].to_numpy()) for column in KEY
    ):
        raise ValueError(f"Candidate roster differs from train in {path}")


@dataclass(frozen=True)
class CandidateLists:
    day: int
    rows: pd.DataFrame
    starts: np.ndarray
    sizes: np.ndarray
    group: np.ndarray
    queries: np.ndarray
    champion: np.ndarray | None

    @property
    def searches(self) -> np.ndarray:
        return self.rows["search_id"].to_numpy()[self.starts]

    @property
    def position(self) -> np.ndarray:
        return np.arange(len(self.rows)) - self.starts[self.group]

    def order(self, score: np.ndarray, *, tie_rank: np.ndarray | None = None) -> np.ndarray:
        score = np.asarray(score, dtype=np.float64)
        if score.shape != (len(self.rows),) or not np.isfinite(score).all():
            raise ValueError("Expected one finite score per candidate")
        if tie_rank is not None:
            return np.lexsort((tie_rank, -score, self.group))
        # The input order is lexical within each list. lexsort preserves it for score ties.
        return np.lexsort((-score, self.group))

    def rank(self, score: np.ndarray) -> np.ndarray:
        order = self.order(score)
        rank = np.empty(len(order), dtype=np.int32)
        rank[order] = self.position + 1
        return rank

    def top(self, score: np.ndarray, width: int = 10) -> np.ndarray:
        if width < 1:
            raise ValueError("Expected a positive cutoff")
        positions = np.arange(width)
        addresses = self.starts[:, None] + np.minimum(positions, self.sizes[:, None] - 1)
        return np.where(positions < self.sizes[:, None], self.order(score)[addresses], -1)


class TrainArchive:
    def __init__(self, project: Path, cache: Path):
        self.project = Path(project).resolve()
        self.cache = Path(cache).resolve()

    def raw_path(self, day: int) -> Path:
        require_day(day)
        return self.cache / "train" / f"day={day}" / "data_0.parquet"

    def champion_path(self, day: int) -> Path:
        require_day(day)
        if day not in CHAMPION_HASHES:
            raise ValueError(f"Champion OOF is unavailable on D{day}")
        return self.project / "artifacts" / "predictions" / "improvement" / f"d{day}_replay.parquet"

    def load(self, day: int, columns: Iterable[str] = (), *, champion: bool | None = None) -> CandidateLists:
        path = self.raw_path(day)
        columns = list(dict.fromkeys(["query", *columns]))
        if unknown := set(columns).difference(RAW_COLUMNS):
            raise ValueError(f"Unsupported raw input columns: {sorted(unknown)}")
        rows = sort_keys(pd.read_parquet(path, columns=KEY + columns), path)
        search_ids = rows["search_id"].to_numpy()
        starts = np.r_[0, np.flatnonzero(search_ids[1:] != search_ids[:-1]) + 1]
        sizes = np.diff(starts, append=len(rows))
        group = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
        queries = normalize_query(rows["query"].iloc[starts]).to_numpy(dtype=object, copy=True)
        missing = queries == ""
        queries[missing] = [f"\0missing/D{day}/{value}" for value in search_ids[starts][missing]]

        champion_score = None
        if champion is True or (champion is None and day in OOF_DAYS):
            replay = self.champion_path(day)
            if sha256(replay) != CHAMPION_HASHES[day]:
                raise ValueError(f"Champion OOF checksum differs on D{day}: {replay}")
            scores = sort_keys(pd.read_parquet(replay, columns=KEY + ["selected"]), replay)
            verify_keys(scores, rows, replay)
            champion_score = scores["selected"].to_numpy(dtype=np.float64)
            if not np.isfinite(champion_score).all():
                raise ValueError(f"Non-finite champion OOF scores on D{day}")
        return CandidateLists(day, rows, starts, sizes, group, queries, champion_score)

    def labels(self, lists: CandidateLists, *, scoring_day: int | None = None) -> np.ndarray:
        """Read evaluation labels, or enforce D−2 when labels will be used for fitting."""
        if scoring_day is not None and lists.day not in mature_days(scoring_day):
            raise ValueError(f"D{lists.day} labels are not mature at D{scoring_day}")
        path = self.raw_path(lists.day)
        frame = sort_keys(pd.read_parquet(path, columns=KEY + ["target"]), path)
        verify_keys(frame, lists.rows, path)
        if not frame["target"].isin((0, 1, 3)).all():
            raise ValueError(f"Unexpected target in {path}")
        return frame["target"].to_numpy(dtype=np.int8)
