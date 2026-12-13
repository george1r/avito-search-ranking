"""Replay a contact specialist as an extra component of the locked two-model policy."""
import csv
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from src import forward_validation as forward
from src.contact_model import PROTOCOL_PATH, contact_predictions
from src.features import KEY
from src.history_age import bootstrap
from src.paths import PRED, REPORT
from src.selection import normalize
from src.validation import load_day, training_days


def blend(base, contact_z, weight):
    return (1 - weight) * base + weight * contact_z


def select_weight(day, inner_days, protocol, get_curve):
    if any(d > day - 2 for d in inner_days):
        raise ValueError(f"Immature outcome used for day {day}")
    if not inner_days:
        return protocol["default_contact_weight"]
    curves = [get_curve(d) for d in inner_days]
    means = {w: np.mean([curve[w] for curve in curves]) for w in protocol["weights"]}
    if not np.isfinite(list(means.values())).all():
        raise ValueError("Non-finite inner-fold score")
    return min(means, key=lambda w: (-means[w], w))


def base_grid(day):
    with (REPORT / f"forward_grid_d{day}.csv").open() as stream:
        return {(int(row["rank_rounds"]), int(row["point_rounds"]), float(row["rank_weight"])):
                float(row["ndcg_at_10"]) for row in csv.DictReader(stream)}


def inner_curve(day, outer_day, base_settings, protocol, base_protocol, probabilities):
    keys, contact = probabilities(day)
    trees = (base_settings["rank_rounds"], base_settings["point_rounds"])
    components = [forward.component_scores(day, base_protocol[name], [n], keys)
                  for name, n in zip(("rank_model", "point_model"), trees)]
    base = forward.blend(components, **base_settings)
    metric, _ = forward.labels_for(day, keys)
    z = normalize(contact, keys.search_id, "z")
    curve = {w: metric(blend(base, z, w)) for w in protocol["weights"]}
    # The zero-weight model must reproduce this exact historical prefix and settings.
    expected = base_grid(day)[(*trees, base_settings["rank_weight"])]
    if abs(curve[0.0] - expected) > 1e-12:
        raise ValueError("Inner baseline differs from previous two-model grid")
    pd.DataFrame({"contact_weight": list(curve), "ndcg_at_10": list(curve.values())}).to_csv(
        REPORT / f"contact_grid_d{outer_day}_from_d{day}.csv", index=False)
    return curve


def evaluate_day(day, choice, protocol, probabilities):
    keys, contact = probabilities(day)
    previous = pd.read_parquet(PRED / "forward" / f"d{day}.parquet")
    if not previous[KEY].equals(keys):
        raise ValueError("Candidate order differs from two-model replay")
    base = previous.forward.to_numpy()
    z = normalize(contact, keys.search_id, "z")
    challenger = blend(base, z, choice["contact_weight"])
    fixed = blend(base, z, protocol["diagnostic_fixed_weight"])
    scores = keys.assign(base=base, contact_probability=contact, challenger=challenger, fixed_5pct=fixed)
    folder = PRED / "contact"
    folder.mkdir(exist_ok=True)
    path = folder / f"d{day}.parquet"
    tmp = path.with_suffix(".parquet.tmp")
    scores.to_parquet(tmp, index=False)
    tmp.replace(path)

    metric, pctr = forward.labels_for(day, keys)
    if not np.array_equal(np.load(PRED / f"pctr_d{day}.npy"), pctr):
        raise ValueError("Archived score vector is in a different candidate order")
    variants = {"base": base, "challenger": challenger, "fixed_5pct": fixed,
                "contact_only": contact, "fixed_default": previous.fixed_default,
                "archived_champion": np.load(PRED / f"cat_point_z_75_d{day}.npy"), "pctr": pctr}
    contacts = int((metric.y == 3).sum())
    row = {"day": day, "candidates": len(keys), "scored_searches": int((metric.idcg > 0).sum()),
           "contacts": contacts, "contact_weight": choice["contact_weight"]}
    ndcg = {}
    for label, score in variants.items():
        ndcg[label] = metric.by_group(score)[metric.idcg > 0]
        row[label] = float(ndcg[label].mean())
        ranked_top = metric.order(score)[metric.top]
        hits = int((metric.y[ranked_top] == 3).sum())
        row[f"contacts_at_10_{label}"] = hits
        row[f"contact_recall_{label}"] = hits / contacts if contacts else None
    contrasts = [(ref, "challenger", ref) for ref in ("base", "fixed_default", "archived_champion", "pctr")]
    contrasts.append(("fixed_5pct_vs_base", "fixed_5pct", "base"))
    for name, left, right in contrasts:
        diff = ndcg[left] - ndcg[right]
        lo, hi = bootstrap(diff, protocol["bootstrap"])
        row.update({f"delta_{name}": float(diff.mean()), f"low_{name}": lo, f"high_{name}": hi})
    return row


def release_checks(table, day):
    final = table.loc[day]
    return {"selected_contact_weight_positive": bool(final.contact_weight > 0),
            "beats_pctr_all_days": bool((table.delta_pctr > 0).all()),
            **{f"lower_bound_above_{ref}": bool(final[f"low_{ref}"] > 0)
               for ref in ("base", "fixed_default", "archived_champion")}}


def run():
    protocol = json.loads(PROTOCOL_PATH.read_text())
    if forward.digest(forward.PROTOCOL_PATH) != protocol["base_protocol_sha256"]:
        raise ValueError("Two-model protocol has changed")
    base_protocol = json.loads(forward.PROTOCOL_PATH.read_text())
    original = json.loads((REPORT / "forward_choices.json").read_text())

    @lru_cache(maxsize=1)
    def probabilities(day):
        keys = load_day(day, KEY)
        return keys, contact_predictions(day, keys, protocol)

    choices = {}
    for day in protocol["days"]:
        settings, mature = forward.choose(day, base_protocol, base_grid)
        expected = dict(settings=settings, tuning_days=mature, fit_days=training_days(day))
        if expected != original[str(day)]:
            raise ValueError(f"Previous two-model policy differs on day {day}")
        def curve(inner_day):
            return inner_curve(inner_day, day, settings, protocol, base_protocol, probabilities)
        weight = select_weight(day, mature, protocol, curve)
        choices[day] = dict(fit_days=training_days(day), tuning_days=mature,
                            base_settings=settings, contact_weight=weight)
    (REPORT / "contact_choices.json").write_text(json.dumps(choices, indent=2))
    print("Choices fixed", choices, flush=True)

    rows = []
    for day, choice in choices.items():
        rows.append(evaluate_day(day, choice, protocol, probabilities))
        print(f"Scored day {day}, NDCG@10 {rows[-1]['challenger']:.9f}", flush=True)
    folds = pd.DataFrame(rows).set_index("day")
    folds.to_csv(REPORT / "contact_folds.csv")
    checks = release_checks(folds, protocol["confirmation_day"])
    release = dict(release=all(checks.values()), checks=checks, protocol_sha256=forward.digest(PROTOCOL_PATH))
    (REPORT / "contact_release.json").write_text(json.dumps(release, indent=2))
    print("Release decision", release, flush=True)


if __name__ == "__main__":
    run()
