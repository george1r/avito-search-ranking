"""Temporal evaluation of a recency-dependent blend, with a pre-specified release rule."""
import json
import time

import numpy as np
import pandas as pd

from src.features import KEY
from src.metrics import RankingMetric
from src.paths import MODEL, PRED, REPORT, ROOT
from src.selection import CONF, combine, normalize
from src.train import fit, record
from src.validation import load_day, training_days

PROTOCOL = ROOT / "configs/history_age_protocol.json"
FIELDS = ["user_known", "user_history_present", "user_logcat_hours_since_view", "user_views_7d"]


def search_history(rows, protocol):
    grouped = rows.groupby("search_id", sort=True)
    stats = grouped.agg(known=("user_known", "max"), present=("user_history_present", "max"),
                        hours=("user_logcat_hours_since_view", "min"), views=("user_views_7d", "max"))
    fraction = stats.hours.div(protocol["age_at_max_weight_hours"]).clip(0, 1)
    stats["gate"] = fraction.fillna(1).where(stats.known.eq(1), 0)
    cuts = protocol["age_bins_hours"]
    edges = [0, *cuts, np.inf]
    labels = [f"{low}-{high}h" for low, high in zip(edges[:-2], edges[1:-1])] + [f"{cuts[-1]}h+"]
    age = pd.cut(stats.hours, edges, labels=labels, right=False).astype("object")
    age = age.fillna("no_category").where(stats.present.eq(1), "no_history")
    stats["stratum"] = age.where(stats.known.eq(1), "unknown")
    return stats


def evaluate(day, caps, protocol, spec):
    expert = protocol["expert"]
    if not (PRED / f"{expert}_d{day}.npy").exists():
        fit(expert, day, frozen={"rounds": protocol["rounds"]})
    for name in [expert, *spec["models"]]:
        checkpoint = json.loads((MODEL / f"{name}_d{day}.json").read_text())
        if checkpoint["training_days"] != training_days(day):
            raise ValueError(f"Incorrect training prefix for {name} day {day}")
    rows = load_day(day, KEY + ["target", "pctr"] + FIELDS)
    metric = RankingMetric(rows.search_id, rows.item_id, rows.target)
    if not np.array_equal(metric.lex, np.arange(len(rows))):
        raise ValueError("Prediction rows must follow lexical key order")
    if not np.array_equal(rows.pctr, np.load(PRED / f"pctr_d{day}.npy")):
        raise ValueError("Inconsistent row order against stored pctr")
    components = {name: np.load(PRED / f"{name}_d{day}.npy") for name in spec["models"]}
    incumbent = combine(spec, rows.search_id, components)
    if not np.array_equal(incumbent, np.load(PRED / f"{protocol['incumbent']}_d{day}.npy")):
        raise ValueError("Could not reproduce frozen incumbent scores")
    expert_scores = normalize(np.load(PRED / f"{expert}_d{day}.npy"), rows.search_id, "z")
    stats = search_history(rows, protocol)
    if not np.array_equal(metric.searches, stats.index):
        raise ValueError("Incorrect query alignment")
    gate = stats.gate.to_numpy()[metric.group]
    stats["incumbent"] = metric.by_group(incumbent)
    baseline = metric(rows.pctr)
    fold_results = []
    for cap in caps:
        start = time.monotonic()
        weight = cap * gate
        candidate = (1 - weight) * incumbent + weight * expert_scores
        seconds = time.monotonic() - start
        paired = metric.by_group(candidate)
        stats[cap] = paired
        name = f"history_age_{int(100 * cap)}"
        path = PRED / f"{name}_d{day}.npy"
        np.save(path, candidate)
        record(name, day, np.nanmean(paired), baseline,
               dict(max_weight=cap, gate_hours=protocol["age_at_max_weight_hours"],
                    incumbent=protocol["incumbent"], expert=expert), 0, seconds, path,
               "Frozen components. Paired differences vs incumbent in history_age_folds.csv.",
               model="blend", fset="component models + category recency",
               hypothesis="Less reliance on view history as category recency increases")
        fold_results.append(dict(day=day, max_weight=cap,
                                 scored_searches=int(stats.incumbent.count()),
                                 incumbent=stats.incumbent.mean(), candidate=np.nanmean(paired),
                                 delta=np.nanmean(paired - stats.incumbent)))
    return stats, fold_results


def bootstrap(delta, protocol):
    rng = np.random.default_rng(protocol["seed"])
    sampled = []
    for start in range(0, protocol["replicates"], 64):
        n = min(64, protocol["replicates"] - start)
        ix = rng.integers(len(delta), size=(n, len(delta)))
        sampled.extend(delta[ix].mean(axis=1))
    return np.quantile(sampled, [0.025, 0.975]).tolist()


def standardize(validation, test, cap):
    reference_share = validation.stratum.value_counts(normalize=True)
    target_share = test.stratum.value_counts(normalize=True)
    positive = validation.dropna(subset=["incumbent"])
    supported = target_share.index.isin(positive.stratum).all()
    if not supported:
        return dict(support=False, incumbent=np.nan, candidate=np.nan, delta=np.nan, effective_queries=0.)
    ratio = target_share.reindex(reference_share.index, fill_value=0) / reference_share
    weight = positive.stratum.map(ratio).to_numpy()
    a = np.average(positive.incumbent, weights=weight)
    b = np.average(positive[cap], weights=weight)
    return dict(support=True, incumbent=a, candidate=b, delta=b-a,
                effective_queries=weight.sum()**2 / np.square(weight).sum())


def drift_row(day, stats):
    return dict(day=day, searches=len(stats), history_share=stats.present.mean(),
                mean_views=stats.views.mean(), median_hours=stats.hours.median(),
                observed_age_searches=stats.hours.count(), mean_gate=stats.gate.mean())


def run():
    protocol = json.loads(PROTOCOL.read_text())
    incumbent = json.loads(CONF.read_text())
    if incumbent["primary"] != protocol["incumbent"]:
        raise ValueError("The pre-registered reference differs from the active model")
    spec = incumbent["candidates"][incumbent["primary"]]
    drift, folds = [], []
    for day in protocol["development_days"]:
        stats, rows = evaluate(day, protocol["max_weights"], protocol, spec)
        folds.extend(rows)
        drift.append(drift_row(day, stats))
    dev = pd.DataFrame(folds)
    gains = dev.groupby("max_weight", sort=True).delta.mean()
    cap = float(gains.idxmax())
    decision = dict(selected_max_weight=cap, mean_development_delta=float(gains.loc[cap]))
    # Persist the development choice before evaluating a single candidate on day 4.
    (REPORT / "history_age_selection.json").write_text(json.dumps(decision, indent=2))
    dev.to_csv(REPORT / "history_age_folds.csv", index=False)
    print("Selected on development", decision, flush=True)

    day = protocol["confirmation_day"]
    validation, rows = evaluate(day, [cap], protocol, spec)
    folds.extend(rows)
    pd.DataFrame(folds).to_csv(REPORT / "history_age_folds.csv", index=False)
    drift.append(drift_row(day, validation))
    delta = (validation[cap] - validation.incumbent).dropna().to_numpy()
    lower, upper = bootstrap(delta, protocol)
    decision.update(confirmation_delta=float(delta.mean()), paired_ci95=[lower, upper])
    buckets = validation.groupby("stratum").agg(searches=("gate", "size"), scored=("incumbent", "count"),
                                                incumbent=("incumbent", "mean"), candidate=(cap, "mean"))
    buckets["delta"] = buckets.candidate - buckets.incumbent
    stress = []
    for test_day in protocol["stress_test_days"]:
        test = search_history(load_day(test_day, KEY + FIELDS), protocol)
        drift.append(drift_row(test_day, test))
        stress.append(dict(test_day=test_day, **standardize(validation, test, cap)))
        buckets[f"d{test_day}_searches"] = test.stratum.value_counts().reindex(buckets.index, fill_value=0)
    buckets.to_csv(REPORT / "history_age_strata.csv")
    pd.DataFrame(drift).to_csv(REPORT / "history_age_drift.csv", index=False)
    pd.DataFrame(stress).to_csv(REPORT / "history_age_stress.csv", index=False)
    last = stress[-1]
    decision.update(last_test_day=last["test_day"], last_day_standardized_delta=last["delta"],
                    release=bool(gains.loc[cap] > 0 and lower > 0 and last["support"] and last["delta"] >= 0))
    (REPORT / "history_age_decision.json").write_text(json.dumps(decision, indent=2))
    print("Temporal evaluation", decision, flush=True)


if __name__ == "__main__":
    run()
