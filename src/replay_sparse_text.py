"""A fixed-weight diagnostic on saved sparse text and champion temporal OOF."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.breakthrough_data import KEY, OOF_DAYS, TrainArchive, mature_days, sha256, sort_keys, verify_keys
from src.breakthrough_eval import RankingEvaluator, paired_intervals, summarize
from src.text_reranker import PROTOCOL_PATH
from src.zero_action_profile import METRICS


def run(project, cache):
    archive = TrainArchive(project, cache)
    protocol = json.loads(PROTOCOL_PATH.read_text())
    weight = protocol["diagnostic_weight"]
    comparison = {}
    reference_frames, candidate_frames = [], []
    for day in OOF_DAYS:
        lists = archive.load(day)
        directory = project / "artifacts/predictions/text"
        path = directory / f"d{day}_scores.parquet"
        manifest = json.loads((directory / f"d{day}_manifest.json").read_text())
        if (manifest["provenance"]["training_days"] != list(mature_days(day))
                or manifest["provenance"]["protocol_sha256"] != sha256(PROTOCOL_PATH)
                or manifest["scores_sha256"] != sha256(path)):
            raise ValueError(f"Unexpected sparse text provenance on D{day}")
        text = sort_keys(pd.read_parquet(path, columns=KEY + ["text_z"]), path)
        verify_keys(text, lists.rows, path)
        scores = (1 - weight) * lists.champion + weight * text["text_z"].to_numpy(dtype=np.float64)
        evaluator = RankingEvaluator(lists, archive.labels(lists))
        reference = evaluator.evaluate()
        candidate = evaluator.evaluate(evaluator.rank_scores(scores))
        reference_frames.append(reference)
        candidate_frames.append(candidate)
        comparison[str(day)] = {"champion": summarize(reference), "sparse_text": summarize(candidate)}

    reference, candidate = map(pd.concat, (reference_frames, candidate_frames))
    return {
        "weight": weight, "exploratory": True, "released": False, "days": comparison,
        "pooled": {"champion": summarize(reference), "sparse_text": summarize(candidate)},
        "paired_intervals": json.loads(
            paired_intervals(candidate, reference, metrics=METRICS)
            .to_json(orient="records", double_precision=15)
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.project, args.cache), indent=2, allow_nan=False) + "\n")
