"""Verify or reproduce the accepted Avito Top-10 submission."""
import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from catboost import CatBoost

from src.features import KEY
from src.forward_validation import digest
from src.improvement_models import BANK, PROTOCOL_PATH
from src.improvement_submission import predict_day
from src.paths import CACHE, RAW, REPORT, ROOT, SUB
from src.submission import align, read_keys, verify_top10
from src.train import cat_matrix

RELEASE_PATH = ROOT / "configs/champion_release.json"
CHECKS_PATH = REPORT / "improvement_submission_checks.json"
ACCEPTED = SUB / "improvement" / "submission-top10.txt"
RAW_FILES = (
    "train.csv.gz",
    "test.csv.gz",
    "sample_submission.csv",
    "packed_sample_submission.csv",
    "pack_submission.py",
)


def verify_digest(path, expected):
    if not path.is_file():
        raise ValueError(f"Required file is missing: {path}")
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, found {actual}")


def verify_sources():
    hashes = json.loads((ROOT / "configs/source_sha256.json").read_text())
    for name in RAW_FILES:
        verify_digest(RAW / name, hashes[name])


def verify_model(path, manifest, loss, seed, rounds):
    model = CatBoost().load_model(str(path))
    params = model.get_all_params()
    # Encoding replaces each categorical column with numeric one-hot features.
    encoded_columns = cat_matrix(pd.DataFrame(columns=manifest["columns"]), manifest["levels"]).columns
    if (params["loss_function"] != loss
            or params["random_seed"] != seed
            or model.tree_count_ != rounds
            or model.get_cat_feature_indices()
            or list(encoded_columns) != model.feature_names_):
        raise ValueError(f"Model metadata differs from the release manifest: {path}")


def load_release():
    release = json.loads(RELEASE_PATH.read_text())
    verify_digest(CHECKS_PATH, release["checks_sha256"])
    checks = json.loads(CHECKS_PATH.read_text())
    verify_digest(ACCEPTED, checks["candidate_sha256"][ACCEPTED.name])
    protocol = json.loads(PROTOCOL_PATH.read_text())
    choice_path = REPORT / "improvement_final_choice.json"
    verify_digest(choice_path, checks["choices_sha256"])
    choice = json.loads(choice_path.read_text())
    verify_digest(PROTOCOL_PATH, choice["protocol_sha256"])
    verify_digest(REPORT / "improvement_validation.json", checks["validation_sha256"])
    setting = choice["selected"]
    origin = choice["origin"]
    training_days = choice["fit_days"]
    tuning_days = choice["tuning_days"]
    if (setting != checks["selected"]
            or origin != min(protocol["stress_days"])
            or training_days != checks["training_days"]
            or not training_days or not tuning_days
            or max(training_days + tuning_days) > origin - 2):
        raise ValueError("Frozen release policy differs from the recorded champion")

    seeds = protocol["seeds"] if setting["family"] == "bag" else [271]
    families = {
        "cat_ir": (seeds, "QuerySoftMax", "ir"),
        "cat_weighted": (seeds, "RMSE", "full"),
    }
    if setting["yeti_weight"]:
        families["yeti"] = ([271], protocol["yeti_loss"], "ir")
    model_names = {f"{family}_s{seed}" for family, (seeds, _, _) in families.items() for seed in seeds}
    if model_names != checks["model_sha256"].keys() or model_names != release["manifest_sha256"].keys():
        raise ValueError("The recorded model inventory differs from the release policy")

    fitted = {}
    rounds = max(protocol["rounds"])
    for family, (seeds, loss, feature_set) in families.items():
        fitted[family] = []
        for seed in seeds:
            name = f"{family}_s{seed}"
            directory = BANK / f"d{origin}" / name
            manifest_path = directory / "manifest.json"
            verify_digest(manifest_path, release["manifest_sha256"][name])
            manifest = json.loads(manifest_path.read_text())
            recipe = manifest["recipe"]
            if (manifest["seed"] != seed or manifest["training_days"] != training_days
                    or manifest["rounds"] != rounds or manifest["kind"] != loss
                    or recipe["training_days"] != training_days or recipe["family"] != family
                    or recipe["feature_set"] != feature_set or recipe["protocol_sha256"] != choice["protocol_sha256"]
                    or manifest["model_sha256"] != checks["model_sha256"][name]):
                raise ValueError(f"Training manifest differs from the release policy: {name}")
            model_path = directory / manifest["model"]
            verify_digest(model_path, manifest["model_sha256"])
            verify_model(model_path, manifest, loss, seed, rounds)
            fitted[family].append((directory, manifest))
    return protocol, setting, fitted, checks, release


def run(output, *, build_cache=False, require_byte_match=False):
    output = output.resolve()
    if output.is_relative_to(SUB) or output.is_relative_to(RAW):
        raise ValueError("Choose an output directory outside the frozen submissions and the raw data")

    protocol, setting, fitted, checks, _ = load_release()
    verify_sources()
    if build_cache:
        from src.features import build as build_features
        from src.prepare import prepare
        from src.retrieval import build as build_retrieval

        prepare()
        build_features()
        build_retrieval()
    for day in protocol["stress_days"]:
        for directory in ("features", "ir"):
            path = CACHE / directory / f"{day:02d}.parquet"
            if not path.is_file():
                raise ValueError(f"Missing prepared file {path}. Run again with --build-cache.")
    sample = read_keys(RAW / "sample_submission.csv")
    reference = (RAW / "packed_sample_submission.csv").read_text(encoding="ascii")
    string_keys = dict.fromkeys(KEY, "string")
    parts = []
    for day in protocol["stress_days"]:
        scores = predict_day(day, setting, protocol, fitted).astype(string_keys)
        parts.append(scores)
        print(f"Scored D{day}: {len(scores):,} candidates", flush=True)
    frame = align(sample, pd.concat(parts, ignore_index=True))
    del parts, scores
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as scratch:
        csv = Path(scratch) / "submission.csv"
        packed = Path(scratch) / ACCEPTED.name
        frame.to_csv(csv, index=False)
        subprocess.run(
            [sys.executable, str(RAW / "pack_submission.py"), str(csv),
             "--candidates", str(RAW / "test.csv.gz"), "--output", str(packed)],
            check=True,
        )
        saved = read_keys(csv, scores=True)
        if not frame.equals(saved):
            raise ValueError("CSV round trip changed scores or candidate order")
        replay = verify_top10(saved, packed.read_text(encoding="ascii"), reference)
        if any(replay[key] != checks[key] for key in replay):
            raise ValueError("Replayed coverage differs from the champion")
        # Compare the official decoded ranking to the frozen payload even when
        # the compressor or floating-point serialization differs by platform.
        verify_top10(saved, ACCEPTED.read_text(encoding="ascii"), reference)
        replay["packed_sha256"] = digest(packed)
        replay["packed_byte_match"] = replay["packed_sha256"] == checks["candidate_sha256"][packed.name]
        replay["csv_sha256"] = digest(csv)
        replay["csv_byte_match"] = replay["csv_sha256"] == checks["candidate_sha256"][csv.name]
        if require_byte_match and not (replay["packed_byte_match"] and replay["csv_byte_match"]):
            raise ValueError(f"Top-10 matches, but output bytes differ: {json.dumps(replay)}")
        for artifact in (csv, packed):
            artifact.replace(output / artifact.name)
    print(json.dumps(replay), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Directory for the regenerated files")
    parser.add_argument("--verify-only", action="store_true", help="Verify the bundled files without raw data")
    parser.add_argument("--build-cache", action="store_true", help="Prepare Parquet features before scoring")
    parser.add_argument("--require-byte-match", action="store_true", help="Require both output SHA-256 values to match")
    args = parser.parse_args()
    if args.verify_only:
        if args.output or args.build_cache or args.require_byte_match:
            parser.error("--verify-only cannot be combined with replay options")
        _, _, fitted, checks, release = load_release()
        print(json.dumps({
            "reference_stepik_ndcg_at_10": release["reference_stepik_ndcg_at_10"],
            "verified_models": sum(map(len, fitted.values())),
            "packed_sha256": checks["candidate_sha256"][ACCEPTED.name],
        }))
    else:
        if args.output is None:
            parser.error("--output is required for replay")
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
        run(args.output, build_cache=args.build_cache, require_byte_match=args.require_byte_match)


if __name__ == "__main__":
    main()
