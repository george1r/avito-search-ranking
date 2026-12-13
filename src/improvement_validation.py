"""One locked temporal policy: seed bagging, top-10 objective, drift, release gate."""
import argparse
import gc
import json
from functools import lru_cache
from itertools import product

import numpy as np
import pandas as pd

from src import forward_validation as forward
from src.features import KEY
from src.history_age import FIELDS, PROTOCOL as HISTORY_PROTOCOL, bootstrap, drift_row, search_history, standardize
from src.improvement_models import PROTOCOL_PATH, SCORES, bank
from src.paths import PRED, REPORT, ROOT
from src.text_validation import verify_raw
from src.validation import load_day, training_days


def mature_days(day, days):
    return [d for d in days if d <= day - 2]


def score(values, setting, protocol):
    index = {r: i for i, r in enumerate(protocol["rounds"])}
    prefix = "bag_" if setting["family"] == "bag" else ""
    weight = setting["rank_weight"]
    base = (weight * values[prefix + "cat_ir"][:, index[setting["rank_rounds"]]]
            + (1 - weight) * values[prefix + "cat_weighted"][:, index[setting["point_rounds"]]])
    added = setting.get("yeti_weight", 0)
    if added == 0:
        return base
    return (1 - added) * base + added * values["yeti"][:, index[setting["yeti_rounds"]]]


def choose_on_mature(day, protocol, strict_settings, get_bank, get_metric):
    eligible = mature_days(day, protocol["days"])
    if not eligible:
        fixed = dict(protocol["default"])
        return dict(fit_days=training_days(day), tuning_days=[], selected=fixed, bag=fixed, inner_grid=[])
    # Callbacks are invoked only for eligible OOF days, never for the outer day.
    sources = {d: (get_bank(d), get_metric(d)) for d in eligible}

    def mean(setting):
        return float(np.mean([metric(score(values, setting, protocol)) for values, metric in sources.values()]))

    bag_grid = []
    for r, p, w in product(protocol["rounds"], protocol["rounds"], protocol["rank_weights"]):
        setting = dict(family="bag", rank_rounds=r, point_rounds=p, rank_weight=w,
                       yeti_rounds=128, yeti_weight=0)
        bag_grid.append(dict(settings=setting, ndcg=mean(setting)))
    best_bag = min(bag_grid, key=lambda a: (-a["ndcg"], a["settings"]["rank_rounds"] + a["settings"]["point_rounds"],
                                          abs(a["settings"]["rank_weight"] - .5), a["settings"]["rank_rounds"]))["settings"]
    strict = dict(family="strict", **strict_settings, yeti_rounds=128, yeti_weight=0)
    grid = []
    for base in (strict, best_bag):
        for r, w in product(protocol["rounds"], protocol["yeti_weights"]):
            setting = dict(base, yeti_rounds=r, yeti_weight=w)
            grid.append(dict(settings=setting, ndcg=mean(setting)))
    if not np.isfinite([x["ndcg"] for x in grid + bag_grid]).all():
        raise ValueError("Invalid inner score")
    chosen = min(grid, key=lambda a: (-a["ndcg"], a["settings"]["yeti_weight"] > 0,
                                      a["settings"]["family"] != "strict", a["settings"]["yeti_rounds"],
                                      a["settings"]["yeti_weight"]))["settings"]
    return dict(fit_days=training_days(day), tuning_days=eligible, selected=chosen,
                bag=best_bag, inner_grid=grid, bag_grid=bag_grid)


def evaluate(day, choice, keys, values, protocol):
    prior = pd.read_parquet(PRED / "forward" / f"d{day}.parquet")
    if not keys.equals(prior[KEY]):
        raise ValueError("Prediction order differs from frozen baseline")
    strict = dict(family="strict", **choice["strict"], yeti_rounds=128, yeti_weight=0)
    np.testing.assert_allclose(score(values, strict, protocol), prior.forward, atol=1e-12, rtol=0)
    metric, pctr = forward.labels_for(day, keys)
    np.testing.assert_array_equal(pctr, np.load(PRED / f"pctr_d{day}.npy"))
    variants = dict(selected=score(values, choice["selected"], protocol),
                    bag=score(values, choice["bag"], protocol),
                    strict=prior.forward.to_numpy(), fixed_default=prior.fixed_default.to_numpy(),
                    archived_champion=np.load(PRED / f"cat_point_z_75_d{day}.npy"),
                    yeti_fixed=score(values, dict(strict, yeti_rounds=128, yeti_weight=.1), protocol),
                    pctr=pctr.to_numpy())
    path = SCORES / f"d{day}_replay.parquet"
    keys.assign(**variants).to_parquet(path, index=False)
    valid = metric.idcg > 0
    paired = {name: metric.by_group(v)[valid] for name, v in variants.items()}
    result = dict(candidates=len(keys), scored_searches=int(valid.sum()),
                  ndcg_at_10={name: float(v.mean()) for name, v in paired.items()},
                  predictions_sha256=forward.digest(path))
    if day == protocol["confirmation_day"]:
        result["paired_differences"] = {}
        for candidate in ("selected", "bag", "yeti_fixed"):
            for ref in ("strict", "fixed_default", "archived_champion"):
                delta = paired[candidate] - paired[ref]
                result["paired_differences"][f"{candidate}_minus_{ref}"] = dict(
                    delta=float(delta.mean()), query_bootstrap_95=bootstrap(delta, protocol["bootstrap"]))
    print(f"Outer D{day}", result["ndcg_at_10"], flush=True)
    return result


def stress(choice, protocol):
    day = protocol["confirmation_day"]
    history = json.loads(HISTORY_PROTOCOL.read_text())
    keys = load_day(day, KEY)
    metric, _ = forward.labels_for(day, keys)
    stats = search_history(load_day(day, KEY + FIELDS), history)
    np.testing.assert_array_equal(stats.index, metric.searches)
    frame = pd.read_parquet(SCORES / f"d{day}_replay.parquet")
    if not keys.equals(frame[KEY]):
        raise ValueError("Stress candidate keys differ")
    stats["incumbent"] = metric.by_group(frame.strict)
    stats["candidate"] = metric.by_group(frame.selected)
    drift = [drift_row(day, stats)]
    standardized = []
    for d in protocol["stress_days"]:
        target = search_history(load_day(d, KEY + FIELDS), history)
        drift.append(drift_row(d, target))
        standardized.append(dict(test_day=d, **standardize(stats, target, "candidate")))
    pd.DataFrame(drift).to_csv(REPORT / "improvement_drift.csv", index=False)
    pd.DataFrame(standardized).to_csv(REPORT / "improvement_standardized.csv", index=False)
    strata = stats.groupby("stratum").agg(searches=("known", "size"), eligible=("incumbent", "count"),
                                          strict=("incumbent", "mean"), selected=("candidate", "mean"))
    strata["delta"] = strata.selected - strata.strict
    strata.to_csv(REPORT / "improvement_history_strata.csv")
    masked_keys, masked = bank(day, protocol, masked=True)
    if not keys.equals(masked_keys):
        raise ValueError("Masked candidate keys differ")
    strict = dict(family="strict", **choice["strict"], yeti_rounds=128, yeti_weight=0)
    a = metric.by_group(score(masked, strict, protocol))
    b = metric.by_group(score(masked, choice["selected"], protocol))
    valid = metric.idcg > 0
    mask_result = dict(strict=float(np.nanmean(a)), selected=float(np.nanmean(b)),
                       delta=float(np.nanmean(b - a)),
                       query_bootstrap_95=bootstrap((b-a)[valid], protocol["bootstrap"]))
    print("History masking", mask_result, flush=True)
    return dict(poststratification=standardized, full_history_masking=mask_result)


def run(choose_only=False):
    protocol = json.loads(PROTOCOL_PATH.read_text())
    original = {name: forward.digest(ROOT / "submissions" / name)
                for name in ("submission.csv", "submission-top10.txt")}
    if original["submission-top10.txt"] != protocol["official_score"]["submission_sha256"]:
        raise ValueError("Active submission differs from the accepted result")
    old_choices = json.loads((REPORT / "forward_choices.json").read_text())

    @lru_cache(maxsize=1)
    def banks(day):
        return bank(day, protocol)

    def get_metric(day):
        return forward.labels_for(day, banks(day)[0])[0]

    choices = {}
    for day in protocol["days"]:
        strict = old_choices[str(day)]["settings"]
        choices[day] = choose_on_mature(day, protocol, strict, lambda d: banks(d)[1], get_metric)
        choices[day]["strict"] = strict
        if choices[day]["tuning_days"] != old_choices[str(day)]["tuning_days"]:
            raise ValueError("Maturity rule differs from the previous protocol")
    choice_path = REPORT / "improvement_choices.json"
    serialized = json.dumps(dict(protocol_sha256=forward.digest(PROTOCOL_PATH), days=choices), indent=2) + "\n"
    if choice_path.exists() and choice_path.read_text() != serialized:
        raise ValueError("Previously frozen choices changed")
    choice_path.write_text(serialized)
    print("Frozen choices before outer evaluation", {d: c["selected"] for d, c in choices.items()}, flush=True)
    if choose_only:
        return
    folds = {}
    for day in protocol["days"]:
        keys, values = banks(day)
        folds[day] = evaluate(day, choices[day], keys, values, protocol)
        del keys, values
        gc.collect()
    banks.cache_clear()
    raw = verify_raw(folds, protocol["days"], score_dir=SCORES)
    # Save the primary result before diagnostic stress computations.
    (REPORT / "improvement_folds.json").write_text(json.dumps(folds, indent=2) + "\n")
    drift = stress(choices[protocol["confirmation_day"]], protocol)
    last = folds[protocol["confirmation_day"]]
    checks = {
        "raw_csv_metric_verified": True,
        "beats_pctr_all_days": all(f["ndcg_at_10"]["selected"] > f["ndcg_at_10"]["pctr"] for f in folds.values()),
        **{f"overall_lower_bound_above_{ref}": last["paired_differences"][f"selected_minus_{ref}"]["query_bootstrap_95"][0] > 0
           for ref in ("strict", "fixed_default", "archived_champion")},
        "test_strata_supported_nonnegative": all(s["support"] and s["delta"] >= 0 for s in drift["poststratification"]),
        "history_masking_nonnegative": drift["full_history_masking"]["delta"] >= 0,
    }
    after = {name: forward.digest(ROOT / "submissions" / name) for name in original}
    if original != after:
        raise ValueError("Accepted submission changed during validation")
    report = dict(release=all(checks.values()), checks=checks, folds=folds, stress=drift,
                  raw_csv_verification=raw, official_score=protocol["official_score"],
                  protocol_sha256=forward.digest(PROTOCOL_PATH), choices_sha256=forward.digest(choice_path),
                  preserved_submission_sha256=after, limitation=protocol["limitation"])
    (REPORT / "improvement_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Release decision", checks, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--choose-only", action="store_true")
    run(choose_only=parser.parse_args().choose_only)
