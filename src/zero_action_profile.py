"""Reconstruct zero-action impression profiles using mature training days."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from src.breakthrough_data import TrainArchive, mature_days, normalize_query
from src.breakthrough_eval import RankingEvaluator, paired_intervals, summarize
from src.selection import normalize

FIELDS = ("price", "item_age_days", "pctr")
METRICS = (
    "ndcg10", "recall10_macro", "zero_active_fraction", "single_miss_recovered_fraction",
    "single_hit_lost_fraction", "outsider_hit1_on_single_misses",
)
PROFILE_KEYS = ["query", "category"]
FIT_DAY = 2
EVAL_DAY = 4
SMOOTHING = 50
ALPHA = 0.20


def numeric_features(lists):
    values = lists.rows[list(FIELDS)].astype("float64").replace([np.inf, -np.inf], np.nan)
    for name in FIELDS[:2]:
        values[name] = np.log1p(values[name].where(values[name] >= 0))
    return values


def profile_rows(lists, values):
    return values.assign(
        query=normalize_query(lists.rows["query"]),
        category=lists.rows["category"].astype("string").fillna(""),
    )


def aggregate(rows):
    grouped = rows.groupby(PROFILE_KEYS, sort=False)
    sums = pd.concat([grouped[list(FIELDS)].sum(), grouped[list(FIELDS)].count()], axis=1,
                     keys=["sum", "count"])
    sums[("support", "rows")] = grouped.size()
    return sums


def history(archive, day):
    tables = {"all": [], "zero_action": []}
    totals = {"searches": 0, "rows": 0, "zero_action_searches": 0, "zero_action_rows": 0}
    for historical_day in mature_days(day):
        lists = archive.load(historical_day, (*FIELDS, "category"), champion=False)
        targets = archive.labels(lists, scoring_day=day)
        zero_searches = np.maximum.reduceat(targets, lists.starts) == 0
        zero_rows = zero_searches[lists.group]
        rows = profile_rows(lists, numeric_features(lists))
        tables["all"].append(aggregate(rows))
        tables["zero_action"].append(aggregate(rows.loc[zero_rows]))
        totals["searches"] += len(zero_searches)
        totals["rows"] += len(rows)
        totals["zero_action_searches"] += int(zero_searches.sum())
        totals["zero_action_rows"] += int(zero_rows.sum())
    return {name: pd.concat(parts).groupby(level=PROFILE_KEYS, sort=False).sum()
            for name, parts in tables.items()}, totals


def without_missing_query(pairs):
    return pairs.loc[pairs.index.get_level_values("query") != ""]


def profile_features(rows, pairs):
    categories = pairs.groupby(level="category", sort=False).sum()
    global_count = categories["count"].sum()
    global_mean = categories["sum"].sum() / global_count.where(global_count > 0)
    category_mean = (categories["sum"] + SMOOTHING * global_mean) / (categories["count"] + SMOOTHING)
    category_mean = category_mean.reindex(rows["category"]).set_axis(rows.index).fillna(global_mean)
    matched = without_missing_query(pairs).reindex(pd.MultiIndex.from_frame(rows[PROFILE_KEYS]))
    matched = matched.set_axis(rows.index).fillna(0)
    mean = (matched["sum"] + SMOOTHING * category_mean) / (matched["count"] + SMOOTHING)
    delta = rows[list(FIELDS)] - mean
    return pd.concat([delta.add_prefix("history_delta_"), delta.abs().add_prefix("history_abs_"),
                      np.log1p(matched[("support", "rows")]).rename("history_log_support")], axis=1)


def design(archive, lists):
    tables, totals = history(archive, lists.day)
    values = numeric_features(lists)
    around = values - values.groupby(lists.group, sort=False).transform("mean")
    base = pd.concat([values, around.add_prefix("list_delta_")], axis=1).assign(
        champion=lists.champion, champion_rank=lists.rank(lists.champion),
        list_size=lists.sizes[lists.group],
        category=pd.to_numeric(lists.rows["category"], errors="coerce"),
    )
    rows = profile_rows(lists, values)
    return {"common": base, **{name: pd.concat([base, profile_features(rows, table)], axis=1)
                               for name, table in tables.items()}}, totals


def run(project, cache):
    archive = TrainArchive(project, cache)
    fit_lists = archive.load(FIT_DAY, (*FIELDS, "category"))
    fit_features, fit_history = design(archive, fit_lists)
    fit_labels = archive.labels(fit_lists, scoring_day=EVAL_DAY)
    fit_eval = RankingEvaluator(fit_lists, fit_labels)
    use = fit_eval.active[fit_lists.group]
    gain = fit_labels[use] / fit_eval.idcg[fit_lists.group[use]]
    weight = 1 / fit_lists.sizes[fit_lists.group[use]]
    weight /= weight.mean()

    eval_lists = archive.load(EVAL_DAY, (*FIELDS, "category"))
    eval_features, eval_history = design(archive, eval_lists)
    incumbent = normalize(eval_lists.champion, eval_lists.group, "z")
    predictions = {}
    for name, features in fit_features.items():
        model = CatBoostRegressor(
            iterations=240, depth=5, learning_rate=.06, loss_function="RMSE",
            random_seed=271, thread_count=4, allow_writing_files=False, verbose=False,
        )
        model.fit(features.loc[use], gain, sample_weight=weight)
        exploratory = model.predict(eval_features[name])
        predictions[name] = incumbent + ALPHA * normalize(exploratory, eval_lists.group, "z")

    evaluator = RankingEvaluator(eval_lists, archive.labels(eval_lists))
    frames = {"champion": evaluator.evaluate()}
    frames.update({name: evaluator.evaluate(evaluator.rank_scores(score))
                   for name, score in predictions.items()})
    intervals = {}
    for left, right in (("common", "champion"), ("all", "champion"), ("all", "common"),
                        ("zero_action", "champion"), ("zero_action", "common"), ("zero_action", "all")):
        pairs = paired_intervals(frames[left], frames[right], metrics=METRICS)
        intervals[f"{left}_vs_{right}"] = json.loads(pairs.to_json(orient="records", double_precision=15))
    return {
        "fit_day": FIT_DAY, "evaluation_day": EVAL_DAY, "exploratory": True, "released": False,
        "history": {str(FIT_DAY): fit_history, str(EVAL_DAY): eval_history},
        "summary": {name: summarize(frame) for name, frame in frames.items()},
        "paired_intervals": intervals,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True, help="Original project with champion OOF replays")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.project, args.cache), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
