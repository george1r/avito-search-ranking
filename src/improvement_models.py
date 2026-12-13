"""Fixed-cap seed bagging and a top-10 objective; never reads outer outcomes."""
import gc
import json
import time

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, CatBoostRegressor, Pool

from src.features import KEY, USER
from src.forward_validation import BANK as FORWARD_BANK, digest
from src.paths import CACHE, MODEL, PRED, ROOT
from src.selection import normalize
from src.train import cat_matrix, encode_categories
from src.validation import features, load_day, load_training, training_days

PROTOCOL_PATH = ROOT / "configs/improvement_protocol.json"
BANK = MODEL / "improvement"
SCORES = PRED / "improvement"


def compatible_recipe(saved, current, *, training):
    if saved == current:
        return True
    # A recorded revision changed only the assertion for normalized, masked
    # predictions. Accept its old training and natural-score caches only.
    if current.get("masked"):
        return False
    revisions = json.loads((ROOT / "configs/improvement_cache_compatibility.json").read_text())
    if training:
        field = "src/improvement_models.py"
        previous = saved["inputs"][field]
        actual = current["inputs"][field]
        expected = dict(current, inputs={**current["inputs"], field: previous})
    else:
        previous, actual = saved["code_sha256"], current["code_sha256"]
        expected = dict(current, code_sha256=previous)
    return [previous, actual] == revisions["old_and_new"] and saved == expected


def prepare(day, family, seed, protocol):
    days = training_days(day)
    if not days or max(days) > day - 2:
        raise ValueError("Immature training labels")
    if seed == 271 and family in ("cat_ir", "cat_weighted") and day in protocol["days"]:
        directory = FORWARD_BANK / f"d{day}"
        path = directory / f"{family}_final.json"
        cfg = json.loads(path.read_text())
        if cfg["training_days"] != days or cfg["seed"] != seed or cfg["rounds"] < max(protocol["rounds"]):
            raise ValueError("Invalid reused seed model")
        provenance = json.loads((directory / f"{family}_provenance.json").read_text())
        if provenance["manifest_sha256"] != digest(path) or provenance["model_sha256"] != digest(directory / cfg["model"]):
            raise ValueError("Reused model changed")
        return directory, cfg
    grouped = family != "cat_weighted"
    fset = "ir" if grouped else "full"
    loss = protocol["yeti_loss"] if family == "yeti" else ("QuerySoftMax" if grouped else "RMSE")
    params = dict(loss_function=loss, iterations=max(protocol["rounds"]), learning_rate=.075,
                  depth=6, random_seed=seed, thread_count=4, verbose=False,
                  allow_writing_files=False, border_count=64, l2_leaf_reg=6)
    directory = BANK / f"d{day}" / f"{family}_s{seed}"
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / "manifest.json"
    inputs = [ROOT / "src" / f"{name}.py" for name in ("improvement_models", "train", "validation", "features", "retrieval")]
    inputs += [CACHE / location / f"{d:02d}.parquet" for d in days for location in ("features", "ir")]
    recipe = dict(params=params, training_days=days, family=family, feature_set=fset,
                  protocol_sha256=digest(PROTOCOL_PATH),
                  inputs={str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p.relative_to(CACHE)): digest(p) for p in inputs})
    if path.exists():
        saved = json.loads(path.read_text())
        if compatible_recipe(saved["recipe"], recipe, training=True) and digest(directory / saved["model"]) == saved["model_sha256"]:
            return directory, saved
        raise ValueError(f"Existing model provenance differs: {path}")
    cols = features(fset)
    print(f"Fitting D{day} {family} seed={seed}; training={days}; fixed cap={params['iterations']}", flush=True)
    started = time.monotonic()
    x, y, sizes = load_training(day, cols, 1 if grouped else 2, grouped)
    mapping = {c: x[c].value_counts().index.astype(int).tolist() for c in ("category", "location_id")}
    x = cat_matrix(encode_categories(x, mapping), mapping)
    groups = np.repeat(np.arange(len(sizes)), sizes) if grouped else None
    weights = None if grouped else np.repeat(sizes.mean() / sizes, sizes)
    cls = CatBoostRanker if grouped else CatBoostRegressor
    model = cls(**params)
    pool = Pool(x, y, group_id=groups, weight=weights)
    model.fit(pool)
    model.save_model(str(directory / "model.cbm"))
    cfg = dict(recipe=recipe, model="model.cbm", columns=cols, levels=mapping,
               kind=loss, rounds=params["iterations"], seed=seed, training_days=days,
               model_sha256=digest(directory / "model.cbm"), rows=len(y), searches=len(sizes),
               training_seconds=time.monotonic() - started)
    path.write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"Finished D{day} {family} seed={seed} in {cfg['training_seconds']:.1f}s", flush=True)
    del x, y, pool, model
    gc.collect()
    return directory, cfg


def component(day, family, seed, protocol, *, masked=False):
    directory, cfg = prepare(day, family, seed, protocol)
    SCORES.mkdir(parents=True, exist_ok=True)
    stem = f"d{day}_{family}_s{seed}" + ("_masked" if masked else "")
    path = SCORES / f"{stem}.parquet"
    manifest_path = SCORES / f"{stem}.json"
    source = CACHE / "features" / f"{day:02d}.parquet"
    recipe = dict(model_sha256=digest(directory / cfg["model"]), rounds=protocol["rounds"], masked=masked,
                  code_sha256=digest(ROOT / "src/improvement_models.py"), features_sha256=digest(source))
    if any(c.startswith("ir_") for c in cfg["columns"]):
        recipe["ir_sha256"] = digest(CACHE / "ir" / f"{day:02d}.parquet")
    if path.exists() and manifest_path.exists():
        saved = json.loads(manifest_path.read_text())
        if compatible_recipe(saved["recipe"], recipe, training=False) and saved["scores_sha256"] == digest(path):
            return pd.read_parquet(path)
        raise ValueError(f"Stale prediction cache: {path}")
    cls = CatBoostRegressor if family == "cat_weighted" else CatBoostRanker
    model = cls().load_model(str(directory / cfg["model"]))
    data = load_day(day, KEY + cfg["columns"])
    scores = data[KEY].copy()
    if masked:
        history = [c for c in cfg["columns"] if (c in USER and c != "user_known") or c.startswith("usr_")]
        profile = data.loc[data.user_history_present.eq(0), history].drop_duplicates()
        if len(profile) != 1:
            raise ValueError("Nonunique missing-history profile")
        present = data.user_history_present.eq(1).to_numpy()
        for col in history:
            data.loc[present, col] = profile[col].iat[0]
    x = cat_matrix(encode_categories(data[cfg["columns"]].astype("float32"), cfg["levels"]), cfg["levels"])
    for rounds in protocol["rounds"]:
        raw = model.predict(x, ntree_end=rounds, thread_count=4)
        scores[f"z_{rounds}"] = normalize(raw, scores.search_id, "z")
    if scores.duplicated(KEY).any() or not np.isfinite(scores.drop(columns=KEY)).all().all():
        raise ValueError("Invalid predictions")
    if masked:
        original = component(day, family, seed, protocol)
        # A mixed search can change the normalisation of an untouched row.
        # Check its raw prediction separately, and check normalized scores in every untouched search.
        mixed = scores.search_id.isin(scores.loc[present, "search_id"]).to_numpy() & ~present
        if mixed.any():
            unchanged = load_day(day, KEY + cfg["columns"]).loc[mixed, cfg["columns"]]
            untouched_x = cat_matrix(encode_categories(unchanged.astype("float32"), cfg["levels"]), cfg["levels"])
            np.testing.assert_equal(x.loc[mixed].to_numpy(), untouched_x.to_numpy())
            for rounds in protocol["rounds"]:
                np.testing.assert_array_equal(model.predict(x.loc[mixed], ntree_end=rounds, thread_count=4),
                                              model.predict(untouched_x, ntree_end=rounds, thread_count=4))
        untouched = ~present & ~mixed
        np.testing.assert_allclose(scores.loc[untouched].drop(columns=KEY), original.loc[untouched].drop(columns=KEY), atol=1e-12, rtol=0)
    scores.to_parquet(path, index=False)
    manifest_path.write_text(json.dumps(dict(recipe=recipe, scores_sha256=digest(path)), indent=2) + "\n")
    del x, data, model
    gc.collect()
    return scores


def bank(day, protocol, *, masked=False):
    result = {}
    keys = None
    for family in ("cat_ir", "cat_weighted", "yeti"):
        seeds = [271] if family == "yeti" else protocol["seeds"]
        variants = []
        for seed in seeds:
            frame = component(day, family, seed, protocol, masked=masked)
            if keys is None:
                keys = frame[KEY].copy()
            if not keys.equals(frame[KEY]):
                raise ValueError("Model candidate keys differ")
            values = frame.drop(columns=KEY).to_numpy()
            if seed == 271:
                result[family] = values
            variants.append(values)
        if family != "yeti":
            result[f"bag_{family}"] = np.mean(variants, axis=0)
    return keys, result
