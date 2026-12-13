"""Refit the validated temporal policy and verify its packed test rankings."""
import gc
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, CatBoostRegressor

from src import forward_validation as forward
from src.features import KEY
from src.improvement_models import PROTOCOL_PATH, SCORES, bank, prepare
from src.improvement_validation import choose_on_mature, mature_days, score
from src.paths import RAW, REPORT, SUB
from src.selection import normalize
from src.submission import align, read_keys, verify_top10
from src.train import cat_matrix, encode_categories
from src.validation import load_day, training_days


def final_choice(origin, protocol):
    old_protocol = json.loads(forward.PROTOCOL_PATH.read_text())
    values, metrics = {}, {}
    for d in mature_days(origin, protocol["days"]):
        keys, values[d] = bank(d, protocol)
        metrics[d], _ = forward.labels_for(d, keys)

    def curve(d):
        return {s: metrics[d](score(values[d], dict(family="strict", **dict(zip(forward.SETTING_FIELDS, s))), protocol))
                for s in forward.settings_grid(old_protocol)}

    strict, prior_days = forward.choose(origin, old_protocol, curve)
    choice = choose_on_mature(origin, protocol, strict, values.__getitem__, metrics.__getitem__)
    if choice["tuning_days"] != prior_days or max(prior_days) > origin - 2:
        raise ValueError("Invalid origin for final model selection")
    choice.update(strict=strict, origin=origin, protocol_sha256=forward.digest(PROTOCOL_PATH))
    path = REPORT / "improvement_final_choice.json"
    frozen = json.dumps(choice, indent=2) + "\n"
    if path.exists() and path.read_text() != frozen:
        raise ValueError("Final choice changed")
    path.write_text(frozen)
    print("Final choice on mature days", prior_days, choice["selected"], flush=True)
    return choice["selected"]


def active_models(origin, setting, protocol):
    seeds = protocol["seeds"] if setting["family"] == "bag" else [271]
    families = {"cat_ir": seeds, "cat_weighted": seeds}
    if setting["yeti_weight"] > 0:
        families["yeti"] = [271]
    return {family: [prepare(origin, family, seed, protocol) for seed in needed]
            for family, needed in families.items()}


def predict_day(day, setting, protocol, fitted):
    """Score a complete day with the same feature order and z-scores as validation."""
    keys = load_day(day, KEY)
    family_scores = {}
    for family, members in fitted.items():
        reference_manifest = members[0][1]
        columns = reference_manifest["columns"]
        levels = reference_manifest["levels"]
        data = load_day(day, KEY + columns)
        if not data[KEY].equals(keys):
            raise ValueError("Feature-to-candidate alignment changed")
        encoded = encode_categories(data[columns].astype("float32"), levels)
        features = cat_matrix(encoded, levels)
        del data
        del encoded

        model_class = CatBoostRegressor if family == "cat_weighted" else CatBoostRanker
        seed_scores = []
        for directory, manifest in members:
            if manifest["columns"] != columns or manifest["levels"] != levels:
                raise ValueError(f"Feature encodings differ within {family}: {directory}")
            model = model_class().load_model(str(directory / manifest["model"]))
            standardized = []
            for rounds in protocol["rounds"]:
                prediction = model.predict(features, ntree_end=rounds, thread_count=4)
                standardized.append(normalize(prediction, keys.search_id, "z"))
            seed_scores.append(np.column_stack(standardized))

        bagged = setting["family"] == "bag" and family != "yeti"
        score_key = f"bag_{family}" if bagged else family
        family_scores[score_key] = np.mean(seed_scores, axis=0)
        del features, seed_scores

    result = keys.assign(score=score(family_scores, setting, protocol))
    if result.duplicated(KEY).any() or not np.isfinite(result.score).all():
        raise ValueError("Invalid ranking")
    return result


def compare_top10(old, new):
    def top(frame):
        ranked = frame.sort_values(["search_id", "score", "item_id"], ascending=[True, False, True])
        ranked = ranked.groupby("search_id", sort=False).head(10)[KEY].copy()
        ranked["position"] = ranked.groupby("search_id", sort=False).cumcount()
        return ranked

    old_top, new_top = top(old), top(new)
    positions = old_top.merge(new_top, on=["search_id", "position"], validate="one_to_one", how="outer")
    if positions.isna().any().any():
        raise ValueError("Query or position mismatch")
    matched = positions.item_id_x.eq(positions.item_id_y).groupby(positions.search_id).sum()
    shared = new_top.merge(old_top[KEY], on=KEY, how="left", indicator=True, validate="one_to_one")
    shared_count = shared._merge.eq("both").groupby(shared.search_id).sum()
    lengths = positions.groupby("search_id").size()
    return dict(searches=len(lengths), candidates=len(new), positions=int(lengths.sum()),
                changed_order_searches=int((matched < lengths).sum()),
                changed_order_share=float((matched < lengths).mean()),
                changed_membership_searches=int((shared_count < lengths).sum()),
                changed_membership_share=float((shared_count < lengths).mean()),
                mean_retained_share=float((shared_count / lengths).mean()))


def run():
    protocol = json.loads(PROTOCOL_PATH.read_text())
    report_path = REPORT / "improvement_validation.json"
    validation = json.loads(report_path.read_text())
    if not (validation["release"] and all(validation["checks"].values()) and
            validation["protocol_sha256"] == forward.digest(PROTOCOL_PATH) and
            validation["choices_sha256"] == forward.digest(REPORT / "improvement_choices.json")):
        raise ValueError("Release criteria not satisfied")
    preserved = validation["preserved_submission_sha256"]
    if {n: forward.digest(SUB / n) for n in preserved} != preserved:
        raise ValueError("Accepted reference changed")
    origin = min(protocol["stress_days"])
    setting = final_choice(origin, protocol)
    gc.collect()
    # Exercise the serving path on a labeled day before predicting the hidden test.
    day = protocol["confirmation_day"]
    choice_d4 = json.loads((REPORT / "improvement_choices.json").read_text())["days"][str(day)]["selected"]
    replay = predict_day(day, choice_d4, protocol, active_models(day, choice_d4, protocol))
    saved = pd.read_parquet(SCORES / f"d{day}_replay.parquet", columns=KEY + ["selected"])
    if not replay[KEY].equals(saved[KEY]):
        raise ValueError("D4 serving replay key mismatch")
    np.testing.assert_allclose(replay.score, saved.selected, rtol=0, atol=1e-12)
    del replay, saved
    gc.collect()
    print("Serving replay matches validated D4 scores", flush=True)
    fitted = active_models(origin, setting, protocol)
    accepted = read_keys(SUB / "submission.csv", scores=True)
    sample = read_keys(RAW / "sample_submission.csv")
    original = align(sample, accepted)
    reference = (RAW / "packed_sample_submission.csv").read_text(encoding="ascii")
    verify_top10(original, (SUB / "submission-top10.txt").read_text(encoding="ascii"), reference)
    parts, churn = [], []
    for day in protocol["stress_days"]:
        frame = predict_day(day, setting, protocol, fitted).astype({k: "string" for k in KEY})
        old = align(frame[KEY], accepted.loc[accepted.search_id.isin(frame.search_id)])
        churn.append(dict(day=day, **compare_top10(old, frame)))
        parts.append(frame)
        print("Scored test day", day, churn[-1], flush=True)
    frame = align(sample, pd.concat(parts, ignore_index=True))
    del parts, original, sample, accepted
    gc.collect()
    dest = SUB / "improvement"
    with tempfile.TemporaryDirectory(dir=SUB) as tmp:
        package = Path(tmp) / "candidate"
        package.mkdir()
        csv, packed = package / "submission.csv", package / "submission-top10.txt"
        frame.to_csv(csv, index=False)
        subprocess.run([sys.executable, str(RAW / "pack_submission.py"), str(csv),
                        "--candidates", str(RAW / "test.csv.gz"), "--output", str(packed)], check=True)
        saved = read_keys(csv, scores=True)
        if not frame.equals(saved):
            raise ValueError("Saved scores differ")
        checks = verify_top10(saved, packed.read_text(encoding="ascii"), reference)
        if sum(d["positions"] for d in churn) != checks["verified_positions"]:
            raise ValueError("Daily churn coverage mismatch")
        hashes = {p.name: forward.digest(p) for p in (csv, packed)}
        if hashes[packed.name] == preserved[packed.name]:
            raise ValueError("Identical packed rankings")
        if {n: forward.digest(SUB / n) for n in preserved} != preserved:
            raise ValueError("Accepted submission changed")
        if dest.exists():
            if any(forward.digest(dest / n) != h for n, h in hashes.items()):
                raise ValueError("Different candidate at destination")
        else:
            package.rename(dest)
    pd.DataFrame(churn).to_csv(REPORT / "improvement_test_churn.csv", index=False)
    checks.update(candidate_sha256=hashes, preserved_sha256=preserved, selected=setting,
                  training_days=training_days(origin), validation_sha256=forward.digest(report_path),
                  choices_sha256=forward.digest(REPORT / "improvement_final_choice.json"),
                  model_sha256={f"{f}_s{cfg['seed']}": forward.digest(directory / cfg["model"])
                                for f, members in fitted.items() for directory, cfg in members},
                  serving_d4_verified=True)
    (REPORT / "improvement_submission_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print("Verified new submission", checks, flush=True)


if __name__ == "__main__":
    run()
