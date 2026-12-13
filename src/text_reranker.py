"""Fit a supervised lexical model using within-search pairs from mature days."""
import json
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier

from src.features import KEY, tokenize
from src.forward_validation import PROTOCOL_PATH as FORWARD_PROTOCOL_PATH, digest
from src.paths import CACHE, PRED, ROOT, connect, sqlpath
from src.selection import normalize
from src.validation import training_days


PROTOCOL_PATH = ROOT / "configs/text_reranker_protocol.json"
SCORE_DIR = PRED / "text"


def load_text(day, *, outcomes=False):
    part = "train" if day < 8 else "test"
    if outcomes and part != "train":
        raise ValueError("Text training requires labeled input")
    path = sqlpath(CACHE / part / f"day={day}/*.parquet")
    fields = "search_id,item_id,coalesce(query,'') as query,coalesce(title,'') as title"
    if outcomes:
        fields += ",target"
    db = connect()
    try:
        rows = db.execute(f"SELECT {fields} FROM read_parquet({path}) ORDER BY search_id,item_id").df()
    finally:
        db.close()
    if rows[KEY].isna().any().any() or rows.duplicated(KEY).any():
        raise ValueError(f"Invalid text candidate keys on day {day}")
    return rows


@lru_cache(maxsize=24000)
def words(text, limit):
    return tuple(tokenize(text)[1][:limit])


def pair_features(query, title):
    query_terms = tuple(dict.fromkeys(query))
    title_terms = tuple(dict.fromkeys(title))
    query_prefixes = tuple(dict.fromkeys(word[:4] for word in query_terms))
    title_prefixes = tuple(dict.fromkeys(word[:4] for word in title_terms))
    terms_in_title = set(title_terms)
    prefixes_in_title = set(title_prefixes)
    yield f"title_start={title[0]}"
    yield f"coverage={sum(word in terms_in_title for word in query_terms)}/{len(query_terms)}"
    yield f"prefix_coverage={sum(p in prefixes_in_title for p in query_prefixes)}/{len(query_prefixes)}"
    for token in title_terms:
        yield f"title={token}"
    for left, right in dict.fromkeys(zip(title, title[1:])):
        yield f"title_bigram={left} {right}"
    for word in query_terms:
        yield f"match={word}:{word in terms_in_title}"
    joined_query = " ".join(query)
    for prefix in title_prefixes:
        yield f"query_title={joined_query}:{prefix}"
        for from_query in query_prefixes:
            yield f"prefix_pair={from_query}:{prefix}"


def hash_batch(rows, protocol, hasher):
    queries = [words(text, protocol["query_word_limit"]) for text in rows["query"]]
    titles = [words(text, protocol["title_word_limit"]) for text in rows.title]
    valid = np.fromiter((bool(q and t) for q, t in zip(queries, titles)), bool, count=len(rows))
    matrix = hasher.transform(pair_features(q, t) if q and t else () for q, t in zip(queries, titles))
    return matrix, valid


def draw_comparisons(rows, size, rng):
    labels = rows.target.to_numpy(dtype=np.int8)
    if not np.isin(labels, (0, 1, 3)).all():
        raise ValueError("Unexpected text training relevance")
    _, starts, counts = np.unique(rows.search_id.to_numpy(), return_index=True, return_counts=True)
    ordered = []
    for start, count in zip(starts, counts):
        group = labels[start:start + count]
        higher, lower = [], []
        for winner in np.flatnonzero(group > 0):
            eligible = np.flatnonzero(group < group[winner])
            if len(eligible) > size:
                eligible = rng.choice(eligible, size=size, replace=False)
            higher.extend([start + winner] * len(eligible))
            lower.extend(start + eligible)
        if higher:
            hi, lo = np.asarray(higher), np.asarray(lower)
            gains = (labels[hi] - labels[lo]).astype(np.float32)
            ordered.append((hi, lo, gains / gains.sum()))
    if not ordered:
        raise ValueError("No text comparisons on training day")
    return tuple(np.concatenate(column) for column in zip(*ordered))


def make_hasher(protocol):
    return FeatureHasher(
        n_features=protocol["hash_features"], input_type="string", alternate_sign=True, dtype=np.float32,
    )


def fit_text(day, protocol):
    days = training_days(day)
    if not days or max(days) > day - 2:
        raise ValueError(f"Incomplete outcome window for the text model on day {day}")
    hasher = make_hasher(protocol)
    batches = []
    metadata = {}
    for earlier in days:
        rows = load_text(earlier, outcomes=True)
        eligible = np.fromiter(
            (bool(words(q, protocol["query_word_limit"]) and words(t, protocol["title_word_limit"]))
             for q, t in zip(rows["query"], rows.title)), bool, count=len(rows),
        )
        rows = rows.loc[eligible]
        rng = np.random.default_rng(protocol["seed"] + earlier)
        high, low, weight = draw_comparisons(rows, protocol["comparisons_per_candidate"], rng)
        selected, inverse = np.unique(np.concatenate([high, low]), return_inverse=True)
        left, right = np.split(inverse, 2)
        label = rng.integers(0, 2, size=len(left), dtype=np.int8)
        matrix, valid = hash_batch(rows.iloc[selected], protocol, hasher)
        if not valid.all():
            raise ValueError("Incomplete pair reached text training")
        differences = matrix[np.where(label, left, right)] - matrix[np.where(label, right, left)]
        batches.append((differences, label, weight / weight.mean()))
        metadata[earlier] = {"comparisons": len(label), "candidates_in_comparisons": len(selected)}

    model = SGDClassifier(
        loss="log_loss", fit_intercept=False, penalty="l2", alpha=protocol["alpha"],
        learning_rate="constant", eta0=protocol["learning_rate"], average=True,
        random_state=protocol["seed"],
    )
    rng = np.random.default_rng(protocol["seed"])
    for _ in range(protocol["epochs"]):
        for index in rng.permutation(len(batches)):
            matrix, label, weight = batches[index]
            model.partial_fit(matrix, label, classes=[0, 1], sample_weight=weight)
    return model, {"training_days": days, "by_training_day": metadata}


def score_text(day, model, protocol):
    rows = load_text(day)
    hasher = make_hasher(protocol)
    raw = np.full(len(rows), np.nan)
    for start in range(0, len(rows), 24000):
        block = rows.iloc[start:start + 24000]
        matrix, valid = hash_batch(block, protocol, hasher)
        if valid.any():
            raw[start + np.flatnonzero(valid)] = model.decision_function(matrix[valid])
    valid = np.isfinite(raw)
    score = np.zeros(len(rows))
    score[valid] = normalize(raw[valid], rows.search_id[valid], "z")
    return rows[KEY].assign(text_z=score, complete_text=valid)


def validation_text(day, protocol):
    SCORE_DIR.mkdir(exist_ok=True)
    path = SCORE_DIR / f"d{day}_scores.parquet"
    manifest_path = SCORE_DIR / f"d{day}_manifest.json"
    days = training_days(day)
    provenance = {
        "training_days": days,
        "protocol_sha256": digest(PROTOCOL_PATH),
        "model_source_sha256": digest(ROOT / "src/text_reranker.py"),
        "tokenizer_source_sha256": digest(ROOT / "src/features.py"),
        "input_sha256": {
            f"day={d}/{source.name}": digest(source)
            for d in [*days, day] for source in sorted((CACHE / "train" / f"day={d}").glob("*.parquet"))
        },
    }
    if path.exists() and manifest_path.exists():
        saved = json.loads(manifest_path.read_text())
        if saved["provenance"] == provenance and saved["scores_sha256"] == digest(path):
            return pd.read_parquet(path), saved
    print(f"Fitting text model for day {day} on {days}", flush=True)
    model, training = fit_text(day, protocol)
    if training["training_days"] != days:
        raise ValueError(f"Text model used an unexpected prefix for day {day}")
    scores = score_text(day, model, protocol)
    temporary = path.with_suffix(".parquet.tmp")
    scores.to_parquet(temporary, index=False)
    temporary.replace(path)
    saved = {
        "provenance": provenance, "training": training, "scores_sha256": digest(path),
        "candidates": len(scores), "complete_text": int(scores.complete_text.sum()),
    }
    manifest_path.write_text(json.dumps(saved, indent=2) + "\n")
    print(f"Scored {len(scores)} candidate rows for day {day}", flush=True)
    return scores, saved


if __name__ == "__main__":
    config = json.loads(PROTOCOL_PATH.read_text())
    forward = json.loads(FORWARD_PROTOCOL_PATH.read_text())
    for prediction_day in forward["days"]:
        validation_text(prediction_day, config)
