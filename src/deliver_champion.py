"""Replay and verify the shipped Avito champion without refitting its models."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.features import KEY
from src.forward_validation import digest
from src.improvement_models import BANK, PROTOCOL_PATH
from src.improvement_submission import predict_day
from src.paths import RAW, REPORT, SUB
from src.submission import align, read_keys, verify_top10


def load_release():
    protocol = json.loads(PROTOCOL_PATH.read_text())
    choice_path = REPORT / "improvement_final_choice.json"
    choice = json.loads(choice_path.read_text())
    checks = json.loads((REPORT / "improvement_submission_checks.json").read_text())
    setting = choice["selected"]
    origin = choice["origin"]
    if (digest(PROTOCOL_PATH) != choice["protocol_sha256"]
            or digest(choice_path) != checks["choices_sha256"]
            or setting != checks["selected"]
            or origin != min(protocol["stress_days"])
            or choice["fit_days"] != checks["training_days"]
            or max(choice["fit_days"] + choice["tuning_days"]) > origin - 2):
        raise ValueError("Frozen release policy differs from the recorded champion")

    expected_models = {family: protocol["seeds"] for family in ("cat_ir", "cat_weighted")}
    if setting["yeti_weight"]:
        expected_models["yeti"] = [271]
    fitted = {}
    for family, seeds in expected_models.items():
        fitted[family] = []
        for seed in seeds:
            name = f"{family}_s{seed}"
            directory = BANK / f"d{origin}" / name
            manifest = json.loads((directory / "manifest.json").read_text())
            if (manifest["seed"] != seed or manifest["training_days"] != choice["fit_days"]
                    or manifest["rounds"] < max(protocol["rounds"])
                    or digest(directory / manifest["model"]) != checks["model_sha256"][name]):
                raise ValueError(f"Frozen model does not match its release digest: {name}")
            fitted[family].append((directory, manifest))
    return protocol, setting, fitted, checks


def run(output):
    protocol, setting, fitted, checks = load_release()
    accepted = SUB / "improvement" / "submission-top10.txt"
    if digest(accepted) != checks["candidate_sha256"][accepted.name]:
        raise ValueError("Shipped champion payload does not match the release digest")

    sample = read_keys(RAW / "sample_submission.csv")
    reference = (RAW / "packed_sample_submission.csv").read_text(encoding="ascii")
    parts = []
    for day in protocol["stress_days"]:
        parts.append(predict_day(day, setting, protocol, fitted).astype({key: "string" for key in KEY}))
        print(f"Scored D{day}: {len(parts[-1]):,} candidates", flush=True)
    frame = align(sample, pd.concat(parts, ignore_index=True))
    del parts
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as scratch:
        csv = Path(scratch) / "submission.csv"
        packed = Path(scratch) / accepted.name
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
        verify_top10(saved, accepted.read_text(encoding="ascii"), reference)
        replay["packed_sha256"] = digest(packed)
        replay["packed_byte_match"] = replay["packed_sha256"] == digest(accepted)
        replay["csv_sha256"] = digest(csv)
        replay["csv_byte_match"] = replay["csv_sha256"] == checks["candidate_sha256"][csv.name]
        for artifact in (csv, packed):
            artifact.replace(output / artifact.name)
    print(json.dumps(replay), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Directory for the regenerated files")
    run(parser.parse_args().output)
