"""Replay the two-model ensemble with a one-day label embargo at both selection levels."""
import argparse
import hashlib
import json
from functools import lru_cache
from itertools import product

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, CatBoostRegressor

from src.features import KEY
from src.history_age import bootstrap
from src.metrics import RankingMetric
from src.paths import CACHE, MODEL, PRED, REPORT, ROOT
from src.selection import normalize
from src.train import SEED, cat_matrix, encode_categories, fit, predict
from src.validation import load_day, training_days


PROTOCOL_PATH = ROOT / "configs/forward_protocol.json"
BANK = MODEL / "forward"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_models(day, protocol):
    days = training_days(day)
    if not days or max(days) >= day - protocol["embargo_full_days"] or SEED != protocol["seed"]:
        raise ValueError(f"Incorrect training prefix or seed for day {day}")
    directory = BANK / f"d{day}"
    directory.mkdir(parents=True, exist_ok=True)
    cap = max(protocol["rounds_grid"])
    inputs = [ROOT / "src" / f"{module}.py" for module in
              ("train", "validation", "features", "retrieval")]
    inputs += [CACHE / location / f"{d:02d}.parquet" for d in days for location in ("features", "ir")]
    provenance = {
        "training_days": days, "rounds": cap, "seed": SEED,
        "input_sha256": {f"{p.parent.name}/{p.name}": digest(p) for p in inputs}
    }
    for name in (protocol["rank_model"], protocol["point_model"]):
        manifest_path = directory / f"{name}_final.json"
        model_path = directory / f"{name}_final.cbm"
        provenance_path = directory / f"{name}_provenance.json"
        if provenance_path.exists() and manifest_path.exists() and model_path.exists():
            saved = json.loads(provenance_path.read_text())
            if saved == dict(provenance, manifest_sha256=digest(manifest_path), model_sha256=digest(model_path)):
                continue
        print(f"Fitting {name}, training days {days}, fixed cap {cap}", flush=True)
        manifest = fit(name, day, final=True, frozen={"rounds": cap}, model_dir=directory)
        if manifest["training_days"] != days or manifest["rounds"] != cap:
            raise ValueError("Unexpected fold manifest")
        provenance_path.write_text(json.dumps(dict(provenance, manifest_sha256=digest(manifest_path),
                                                   model_sha256=digest(model_path)), indent=2))


def settings_grid(protocol):
    return list(product(protocol["rounds_grid"], protocol["rounds_grid"], protocol["rank_weight_grid"]))


SETTING_FIELDS = ["rank_rounds", "point_rounds", "rank_weight"]


def choose(day, protocol, get_curve):
    """Only request curves for OOF days with a complete outcome window by this origin."""
    mature = [d for d in protocol["days"] if protocol["first_fitted_validation_day"] <= d
              and d + 1 + protocol["embargo_full_days"] <= day]
    if not mature:
        return dict(protocol["default"]), mature
    curves = [get_curve(d) for d in mature]
    def criterion(setting):
        rank, point, weight = setting
        scores = [curve[setting] for curve in curves]
        if not np.isfinite(scores).all():
            raise ValueError(f"Missing inner score for {setting}")
        return (-float(np.mean(scores)), rank + point, abs(weight - 0.5), rank, weight)
    chosen = min(settings_grid(protocol), key=criterion)
    return dict(zip(SETTING_FIELDS, chosen)), mature


def component_scores(day, name, rounds, keys):
    directory = BANK / f"d{day}"
    cfg = json.loads((directory / f"{name}_final.json").read_text())
    if cfg["training_days"] != training_days(day) or cfg["rounds"] < max(rounds):
        raise ValueError("Selected tree prefix unavailable or from wrong training days")
    cls = {"QuerySoftMax": CatBoostRanker, "RMSE": CatBoostRegressor}[cfg["kind"]]
    model = cls().load_model(str(directory / cfg["model"]))
    data = load_day(day, KEY + cfg["columns"])
    if not keys.equals(data[KEY]) or data.duplicated(KEY).any():
        raise ValueError("Misaligned candidate keys")
    x = cat_matrix(encode_categories(data[cfg["columns"]].astype("float32"), cfg["levels"]), cfg["levels"])
    return {n: normalize(predict(model, x, cfg["kind"], n), keys.search_id, "z") for n in rounds}


def blend(components, rank_rounds, point_rounds, rank_weight):
    rank, point = components
    return rank_weight * rank[rank_rounds] + (1 - rank_weight) * point[point_rounds]


def labels_for(day, keys):
    evaluated = load_day(day, KEY + ["target", "pctr"])
    if not keys.equals(evaluated[KEY]):
        raise ValueError("Misaligned outcome keys")
    return RankingMetric(evaluated.search_id, evaluated.item_id, evaluated.target), evaluated.pctr


def inner_grid(day, protocol):
    keys = load_day(day, KEY)
    rounds = protocol["rounds_grid"]
    models = [component_scores(day, protocol[k], rounds, keys) for k in ("rank_model", "point_model")]
    metric, _ = labels_for(day, keys)
    curve = {s: metric(blend(models, *s)) for s in settings_grid(protocol)}
    table = pd.DataFrame([(*s, score) for s, score in curve.items()],
                         columns=SETTING_FIELDS + ["ndcg_at_10"])
    table.insert(0, "inner_day", day)
    table.to_csv(REPORT / f"forward_grid_d{day}.csv", index=False)
    return curve


def evaluate_day(day, choice, protocol, out_dir):
    keys = load_day(day, KEY)
    default = protocol["default"]
    components = []
    for model_key, tree_key in (("rank_model", "rank_rounds"), ("point_model", "point_rounds")):
        rounds = sorted({choice[tree_key], default[tree_key]})
        components.append(component_scores(day, protocol[model_key], rounds, keys))
    scores = keys.copy()
    scores["forward"] = blend(components, **choice)
    scores["fixed_default"] = blend(components, **default)
    path = out_dir / f"d{day}.parquet"
    temporary = path.with_suffix(".parquet.tmp")
    scores.to_parquet(temporary, index=False)
    temporary.replace(path)

    metric, pctr = labels_for(day, keys)
    champion = np.load(PRED / f"cat_point_z_75_d{day}.npy")
    saved_pctr = np.load(PRED / f"pctr_d{day}.npy")
    if not np.array_equal(saved_pctr, pctr.to_numpy()):
        raise ValueError("Historical prediction order mismatch")
    by_query = pd.DataFrame({"forward": metric.by_group(scores.forward),
                             "fixed_default": metric.by_group(scores.fixed_default),
                             "archived_champion": metric.by_group(champion),
                             "pctr": metric.by_group(pctr)}, index=metric.searches)
    eligible = by_query.loc[metric.idcg > 0]
    if not np.isfinite(eligible.to_numpy()).all():
        raise ValueError("Invalid NDCG in an eligible search")
    result = dict(day=day, candidates=len(keys), searches=len(by_query), scored_searches=len(eligible),
                  **choice, **eligible.mean().to_dict())
    for reference in ("fixed_default", "archived_champion", "pctr"):
        delta = (eligible.forward - eligible[reference]).to_numpy()
        ci = bootstrap(delta, {"replicates": protocol["paired_bootstrap_samples"],
                               "seed": protocol["paired_bootstrap_seed"]})
        result.update({f"delta_{reference}": float(delta.mean()), f"low_{reference}": ci[0],
                       f"high_{reference}": ci[1]})
    return result


def run(protocol, prepare_only=False):
    if prepare_only:
        for day in protocol["days"]:
            prepare_models(day, protocol)
        return
    decisions = {}
    get_curve = lru_cache(maxsize=None)(lambda day: inner_grid(day, protocol))
    for day in protocol["days"]:
        chosen, inner_days = choose(day, protocol, get_curve)
        decisions[day] = dict(settings=chosen, tuning_days=inner_days, fit_days=training_days(day))
        (REPORT / "forward_choices.json").write_text(json.dumps(decisions, indent=2))
        prepare_models(day, protocol)
    print("Choices frozen", decisions, flush=True)

    out_dir = PRED / "forward"
    out_dir.mkdir(exist_ok=True)
    folds = []
    for day, decision in decisions.items():
        folds.append(evaluate_day(day, decision["settings"], protocol, out_dir))
        print("Scored day", day, folds[-1]["forward"], flush=True)
    table = pd.DataFrame(folds).set_index("day")
    table.to_csv(REPORT / "forward_folds.csv")
    last = table.loc[protocol["confirmation_day"]]
    checks = {"beats_pctr_all_days": bool((table.delta_pctr > 0).all()),
              "lower_bound_above_default": bool(last.low_fixed_default > 0),
              "lower_bound_above_champion": bool(last.low_archived_champion > 0)}
    decision = {"checks": checks, "release": all(checks.values()),
                "protocol_sha256": digest(PROTOCOL_PATH)}
    (REPORT / "forward_release.json").write_text(json.dumps(decision, indent=2))
    print("Release decision", decision, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    run(json.loads(PROTOCOL_PATH.read_text()), parser.parse_args().prepare_only)
