"""Refit the frozen candidates, score visible test searches and verify the official payload."""
import argparse
import base64
import hashlib
import json
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor, CatBoostRanker

from src.features import KEY
from src.history import prior
from src.paths import MODEL, RAW, REPORT, SUB
from src.selection import CONF, combine, manifest
from src.train import cat_matrix, encode_categories, fit, predict
from src.validation import load_day


def read_keys(path: Path, scores=False):
    return pd.read_csv(path, usecols=None if scores else KEY, dtype={k:"string" for k in KEY},
                       keep_default_na=False, float_precision="round_trip")


def align(sample, scores):
    if list(scores.columns) != KEY+["score"] or len(scores)!=len(sample):
        raise ValueError("Invalid submission schema or row count")
    for frame in (sample,scores):
        if frame[KEY].isna().any().any() or frame[KEY].eq("").any().any() or frame.duplicated(KEY).any():
            raise ValueError("Invalid or duplicate candidate key")
    result=sample[KEY].merge(scores,on=KEY,how="left",sort=False,validate="one_to_one")
    if not np.isfinite(result.score.to_numpy(float)).all() or not result[KEY].equals(sample[KEY]):
        raise ValueError("Missing or non-finite score, or changed sample order")
    return result


def verify_top10(frame, packed, reference):
    lines=packed.splitlines()
    ref=reference.splitlines()
    if len(lines)!=3 or lines[:2]!=ref[:2] or lines[0]!="BOOTCAMP-TOP10-1":
        raise ValueError("Invalid header or test fingerprint")
    ordered=frame.sort_values(KEY,ignore_index=True)
    by=ordered.groupby("search_id",sort=False)
    sizes=by.size().to_numpy()
    dtype="u1" if max(sizes)<=256 else ("<u2" if max(sizes)<=65536 else "<u4")
    payload=np.frombuffer(zlib.decompress(base64.b64decode(lines[2],validate=True)),dtype=dtype)
    offsets=np.r_[0,np.cumsum(sizes)]
    scores=ordered.score.to_numpy()
    # Canonical candidate order is lexical. Stable descending sort preserves it on ties.
    expected=np.concatenate([np.argsort(-scores[start:end],kind="stable")[:10]
                             for start,end in zip(offsets[:-1],offsets[1:])])
    if not np.array_equal(expected,payload):
        raise ValueError("Decoded top-10 differs from local ranking")
    return {"rows":len(frame),"searches":len(sizes),"verified_positions":len(expected),
            "test_fingerprint":lines[1],"all_scores_finite":True,"sample_order_exact":True}


def score_model(name,day):
    cfg=json.loads((MODEL/f"{name}_final.json").read_text())
    path=MODEL/cfg["model"]
    classes={"MultiClass":CatBoostClassifier,"RMSE":CatBoostRegressor,"QuerySoftMax":CatBoostRanker,"PairLogit":CatBoostRanker}
    cat=cfg["kind"] in classes
    model=classes[cfg["kind"]]().load_model(str(path)) if cat else lgb.Booster(model_file=str(path))
    data=load_day(day,KEY+cfg["columns"])
    keys=data[KEY]
    x=encode_categories(data[cfg["columns"]].astype("float32"),cfg["levels"])
    if cat: x=cat_matrix(x,cfg["levels"])
    return keys,predict(model,x,cfg["kind"],cfg["rounds"])


def run(predict_only=False):
    config=json.loads(CONF.read_text())
    specs=config["candidates"]
    components=sorted({n for spec in specs.values() for n in spec["models"]})
    if not predict_only:
        for name in components:
            print("Fitting",name,flush=True)
            fit(name,8,final=True,frozen=manifest(name,3))
    blocks={n:[] for n in specs}
    for day in range(8,13):
        pred={}
        keys=None
        for n in components:
            model_keys,pred[n]=score_model(n,day)
            if keys is None: keys=model_keys
            elif not keys.equals(model_keys): raise ValueError("Component key mismatch")
        h=prior(day,4) if any(s.get("history") for s in specs.values()) else None
        if h is not None and not keys.equals(h[KEY]): raise ValueError("History key mismatch")
        for n,s in specs.items():
            blocks[n].append(keys.assign(score=combine(s,keys.search_id,pred,h)))
        print("Scored day",day,flush=True)
    sample=read_keys(RAW/"sample_submission.csv")
    reference=(RAW/"packed_sample_submission.csv").read_text(encoding="ascii")
    checks={}
    for n,parts in blocks.items():
        dest=SUB if n==config["primary"] else SUB/"alternative"
        dest.mkdir(exist_ok=True)
        frame=align(sample,pd.concat(parts,ignore_index=True).astype({k:"string" for k in KEY}))
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            full=Path(tmp)/"submission.csv"
            packed=Path(tmp)/"submission-top10.txt"
            frame.to_csv(full,index=False)
            subprocess.run([sys.executable,str(RAW/"pack_submission.py"),str(full),
                            "--candidates",str(RAW/"test.csv.gz"),"--output",str(packed)],check=True)
            saved=read_keys(full,scores=True)
            if not saved.equals(frame): raise ValueError("CSV round trip changed a key or score")
            checks[n]=verify_top10(saved,packed.read_text(encoding="ascii"),reference)
            for path in (full,packed):
                with path.open("rb") as stream:
                    checks[n][path.name+"_sha256"]=hashlib.file_digest(stream,"sha256").hexdigest()
                path.replace(dest/path.name)
    (REPORT/"submission_checks.json").write_text(json.dumps(checks,indent=2))
    print("Verified",checks,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--predict-only",action="store_true")
    run(parser.parse_args().predict_only)
