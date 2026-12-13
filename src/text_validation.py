"""Replay the three-component ranking policy and validate its NDCG from raw labels."""
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from src import forward_validation as forward
from src.contact_validation import base_grid
from src.features import KEY
from src.history_age import bootstrap
from src.paths import PRED, RAW, REPORT, connect
from src.text_reranker import PROTOCOL_PATH, SCORE_DIR, validation_text
from src.validation import training_days


def blend(base, text, weight):
    return (1 - weight) * base + weight * text


def select_weight(day, eligible, settings, protocol, inner_curve):
    if any(earlier > day - 2 for earlier in eligible):
        raise ValueError(f"Immature outcome used to choose the text weight for day {day}")
    curves = {earlier: inner_curve(earlier, settings) for earlier in eligible}
    if not curves:
        return protocol["default_weight"], curves
    means = {w: float(np.mean([curve[w] for curve in curves.values()])) for w in protocol["weights"]}
    if not np.isfinite(list(means.values())).all():
        raise ValueError("Invalid NDCG in the text weight grid")
    return min(means, key=lambda w: (-means[w], w)), curves


def score_inner(day, settings, weights, base_protocol, text):
    keys, z = text[KEY], text.text_z.to_numpy()
    components = [
        forward.component_scores(day, base_protocol[name], [settings[trees]], keys)
        for name, trees in (("rank_model", "rank_rounds"), ("point_model", "point_rounds"))
    ]
    base = forward.blend(components, **settings)
    metric, _ = forward.labels_for(day, keys)
    return {w: metric(blend(base, z, w)) for w in weights}


def evaluate(day, text, weight, protocol):
    keys = text[KEY]
    prior = pd.read_parquet(PRED / "forward" / f"d{day}.parquet")
    if not prior[KEY].equals(keys):
        raise ValueError(f"Text and base candidate order differ on day {day}")
    base, fixed, z = prior.forward.to_numpy(), prior.fixed_default.to_numpy(), text.text_z.to_numpy()
    metric, pctr = forward.labels_for(day, keys)
    np.testing.assert_array_equal(pctr, np.load(PRED / f"pctr_d{day}.npy"))
    variants = {
        "challenger": blend(base, z, weight),
        "base": base,
        "fixed_default": fixed,
        "archived_champion": np.load(PRED / f"cat_point_z_75_d{day}.npy"),
        "pctr": pctr,
        "diagnostic_5pct": blend(base, z, protocol["diagnostic_weight"]),
        "text_only": z,
    }
    if weight == 0:
        np.testing.assert_array_equal(variants["challenger"], base)
    keyed = keys.assign(**variants)
    path = SCORE_DIR / f"d{day}_replay.parquet"
    temporary = path.with_suffix(".parquet.tmp")
    keyed.to_parquet(temporary, index=False)
    temporary.replace(path)

    eligible = metric.idcg > 0
    paired = {name: metric.by_group(score)[eligible] for name, score in variants.items()}
    fold = {
        "candidates": len(keys), "scored_searches": int(eligible.sum()),
        "complete_text_candidates": int(text.complete_text.sum()), "text_weight": weight,
        "ndcg_at_10": {name: float(values.mean()) for name, values in paired.items()},
    }
    if day == protocol["confirmation_day"]:
        contrasts = [
            ("challenger", reference)
            for reference in ("base", "fixed_default", "archived_champion")
        ] + [("diagnostic_5pct", "base")]
        fold["paired_differences"] = {}
        for alternative, reference in contrasts:
            diff = paired[alternative] - paired[reference]
            fold["paired_differences"][f"{alternative}_minus_{reference}"] = {
                "delta": float(diff.mean()), "query_bootstrap_95": bootstrap(diff, protocol["bootstrap"]),
            }
    return fold


def verify_raw(folds, days, *, score_dir=SCORE_DIR):
    """Recompute official scores after a full keyed join to the organizer's CSV."""
    columns = list(folds[days[0]]["ndcg_at_10"])
    ranks = ", ".join(
        f"row_number() over (partition by search_id order by {name} desc, item_id asc) as pos_{name}"
        for name in ("target", *columns)
    )
    dcgs = ", ".join(
        f"sum(case when pos_{name} <= 10 then target / log2(pos_{name} + 1) else 0 end) as dcg_{name}"
        for name in ("target", *columns)
    )
    means = ", ".join(f"avg(dcg_{name} / dcg_target)" for name in columns)
    invalid_scores = " or ".join(f"{name} is null or not isfinite({name})" for name in columns)
    db = connect()
    try:
        db.execute("""
            create temp table labels as
            select cast(day as integer) as day, search_id, item_id,
                   cast(target as integer) as target, cast(pctr as double) as raw_pctr
            from read_csv(?, all_varchar=true, parallel=false)
            where cast(day as integer) in (select unnest(?))
        """, [str(RAW / "train.csv.gz"), days])
        independent = {}
        for day in days:
            db.execute("""
                create or replace temp table joined as
                select *, labels.item_id as found_label, replay.item_id as found_replay
                from (select * from labels where day=?) labels
                full outer join read_parquet(?) as replay using (search_id,item_id)
            """, [day, str(score_dir / f"d{day}_replay.parquet")])
            rows, distinct, invalid = db.execute(f"""
                select count(*), count(distinct (search_id,item_id)),
                       count_if(found_label is null or found_replay is null
                                or raw_pctr is distinct from pctr or {invalid_scores})
                from joined
            """).fetchone()
            searches, *values = db.execute(f"""
                with ranked as (select *, {ranks} from joined),
                     by_search as (select search_id, {dcgs} from ranked group by search_id)
                select count(*), {means} from by_search where dcg_target > 0
            """).fetchone()
            expected = folds[day]
            if invalid or rows != distinct or rows != expected["candidates"] or searches != expected["scored_searches"]:
                raise ValueError(f"Raw labels and prediction coverage differ on day {day}")
            np.testing.assert_allclose(values, [expected["ndcg_at_10"][c] for c in columns], atol=1e-12, rtol=0)
            independent[day] = {
                "matched_candidates": rows, "scored_searches": searches, "ndcg_at_10": dict(zip(columns, values)),
            }
            print(f"Raw CSV cross-check passed on day {day}", flush=True)
        return independent
    finally:
        db.close()


def run():
    protocol = json.loads(PROTOCOL_PATH.read_text())
    if forward.digest(forward.PROTOCOL_PATH) != protocol["forward_protocol_sha256"]:
        raise ValueError("Previously locked forward protocol has changed")
    base_protocol = json.loads(forward.PROTOCOL_PATH.read_text())
    protocol["confirmation_day"] = base_protocol["confirmation_day"]
    previous = json.loads((REPORT / "forward_choices.json").read_text())

    @lru_cache(maxsize=1)
    def textual(day):
        return validation_text(day, protocol)

    def inner_curve(day, settings):
        scores, _ = textual(day)
        curve = score_inner(day, settings, protocol["weights"], base_protocol, scores)
        key = (settings["rank_rounds"], settings["point_rounds"], settings["rank_weight"])
        np.testing.assert_allclose(curve[0.0], base_grid(day)[key], atol=1e-12, rtol=0)
        return curve

    choices = {}
    for day in base_protocol["days"]:
        settings, eligible = forward.choose(day, base_protocol, base_grid)
        strict = {"settings": settings, "tuning_days": eligible, "fit_days": training_days(day)}
        if strict != previous[str(day)]:
            raise ValueError(f"Forward baseline settings differ on day {day}")
        weight, curves = select_weight(day, eligible, settings, protocol, inner_curve)
        choices[day] = {**strict, "text_weight": weight, "inner_ndcg_at_10": curves}
    (REPORT / "text_choices.json").write_text(json.dumps(choices, indent=2) + "\n")
    print("Choices frozen before scoring outer folds", choices, flush=True)

    folds, manifests = {}, {}
    for day, choice in choices.items():
        text, manifests[day] = textual(day)
        fold = evaluate(day, text, choice["text_weight"], protocol)
        folds[day] = fold
        print(f"Scored day {day}: {fold['ndcg_at_10']}", flush=True)
    independent = verify_raw(folds, base_protocol["days"])
    last = folds[protocol["confirmation_day"]]
    checks = {
        "raw_csv_metric_verified": True,
        "selected_weight_positive": last["text_weight"] > 0,
        "beats_pctr_all_days": all(f["ndcg_at_10"]["challenger"] > f["ndcg_at_10"]["pctr"] for f in folds.values()),
        **{
            f"lower_bound_above_{ref}": last["paired_differences"][f"challenger_minus_{ref}"]["query_bootstrap_95"][0] > 0
            for ref in ("base", "fixed_default", "archived_champion")
        },
    }
    report = {
        "release": all(checks.values()), "checks": checks, "choices": choices, "folds": folds,
        "model_provenance": manifests, "raw_csv_verification": independent,
        "protocol_sha256": forward.digest(PROTOCOL_PATH),
    }
    (REPORT / "text_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Release decision", checks, flush=True)


if __name__ == "__main__":
    run()
