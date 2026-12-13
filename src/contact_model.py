"""Fit the binary contact model using every candidate of each mature training day."""
import json

import lightgbm as lgb
import numpy as np

from src.features import KEY
from src.forward_validation import digest
from src.paths import CACHE, MODEL, ROOT
from src.train import encode_categories
from src.validation import features, load_day, load_training, training_days


PROTOCOL_PATH = ROOT / "configs/contact_protocol.json"


def fit_contact(day, protocol):
    days = training_days(day)
    if not days or max(days) > day - 2:
        raise ValueError(f"No valid training prefix for day {day}")
    folder = MODEL / "contact" / f"d{day}"
    folder.mkdir(parents=True, exist_ok=True)
    model_path, manifest_path = folder / "binary.txt", folder / "manifest.json"
    columns = features(protocol["contact_feature_set"])
    inputs = [CACHE / "features" / f"{d:02d}.parquet" for d in days]
    inputs += [ROOT / "src" / f"{s}.py" for s in ("contact_model", "features", "validation", "train")]
    recipe = {"fit_days": days, "columns": columns, "params": protocol["contact_model"],
              "rounds": protocol["contact_rounds"], "protocol_sha256": digest(PROTOCOL_PATH),
              "input_sha256": {f"{p.parent.name}/{p.name}": digest(p) for p in inputs}}
    if manifest_path.exists() and model_path.exists():
        saved = json.loads(manifest_path.read_text())
        if saved["recipe"] == recipe and saved["model_sha256"] == digest(model_path):
            return saved

    x, y, groups = load_training(day, columns, sample=1, positive_only=False)
    target = (y == 3).astype("int8")
    if np.unique(target).size != 2:
        raise ValueError("Both contact outcomes are required")
    levels = {col: x[col].value_counts().index.astype(int).tolist() for col in ("category", "location_id")}
    encode_categories(x, levels)
    dataset = lgb.Dataset(x, label=target, categorical_feature=list(levels))
    model = lgb.train(recipe["params"], dataset, num_boost_round=recipe["rounds"])
    temp = model_path.with_suffix(".tmp")
    model.save_model(str(temp))
    temp.replace(model_path)
    saved = {"recipe": recipe, "levels": levels, "training_rows": len(y), "training_searches": len(groups),
             "training_contacts": int(target.sum()), "model_sha256": digest(model_path)}
    manifest_path.write_text(json.dumps(saved, indent=2))
    print(f"Fitted contact model for day {day}, prefix {days}, {target.sum()} contacts / {len(y)} candidates",
          flush=True)
    return saved


def contact_predictions(day, keys, protocol):
    manifest = fit_contact(day, protocol)
    columns = manifest["recipe"]["columns"]
    frame = load_day(day, KEY + columns)
    if not frame[KEY].equals(keys) or frame.duplicated(KEY).any():
        raise ValueError(f"Misaligned contact model candidates on day {day}")
    x = encode_categories(frame[columns].astype("float32"), manifest["levels"])
    model = lgb.Booster(model_file=str(MODEL / "contact" / f"d{day}" / "binary.txt"))
    probability = model.predict(x, num_threads=protocol["contact_model"]["num_threads"])
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("Invalid contact probabilities")
    return probability


if __name__ == "__main__":
    config = json.loads(PROTOCOL_PATH.read_text())
    for origin in config["days"]:
        fit_contact(origin, config)
