"""Expanding-window evaluation with a full calendar day for label maturity."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from src.paths import CACHE, connect, sqlpath
from src.features import RAW_FEATURES, USER, KEY


def training_days(start: int) -> list[int]:
    available = sorted(int(p.name[4:]) for p in (CACHE/"train").glob("day=*"))
    return [day for day in available if day <= start-2]


def features(name: str) -> list[str]:
    if name=="raw": return RAW_FEATURES.copy()
    cols=pq.read_schema(CACHE/"features/00.parquet").names
    cols=[c for c in cols if c not in KEY+["target","day"]]
    if name=="ctx": return [c for c in cols if not c.startswith(("txt_","usr_"))]
    if name=="no_text": return [c for c in cols if not c.startswith("txt_") and c!="usr_sim_interest"]
    if name=="no_user": return [c for c in cols if c not in USER and not c.startswith("usr_")]
    if name in ("ir", "ir_nohistory"):
        from src.retrieval import IR
        if name == "ir_nohistory":
            cols = [c for c in cols if (c not in USER or c == "user_known") and not c.startswith("usr_")]
        return cols+IR
    if name=="full": return cols
    raise ValueError(name)


def load_day(day: int, columns: list[str], sample: int=1, positive_only: bool=False):
    """Read an entire group or none. Order is deterministic for training and scoring."""
    raw=set(columns).issubset(RAW_FEATURES+KEY+["target","day"])
    location = CACHE/("train" if day<8 else "test")/f"day={day}/*.parquet" if raw else CACHE/f"features/{day:02d}.parquet"
    db=connect()
    # All equal pctr values receive the same distance to the adjacent distinct
    # value, including boundary ties. Candidate IDs never resolve feature ties.
    select=", ".join((f'coalesce(max("{c}") over (partition by search_id,pctr),0) as "{c}"'
                      if c in ("ctx_p_prev","ctx_p_next") else f'"{c}"') for c in columns)
    condition=f"hash(search_id)%{sample}=0" if sample>1 else "true"
    positive="QUALIFY max(target) OVER (PARTITION BY search_id)>0" if positive_only else ""
    source=f"read_parquet({sqlpath(location)}) AS base"
    if any(c.startswith("ir_") for c in columns):
        ir=sqlpath(CACHE/f"ir/{day:02d}.parquet")
        source+=f" JOIN read_parquet({ir}) AS ir_features USING(search_id,item_id)"
    query=f"SELECT {select} FROM {source} WHERE {condition} {positive} ORDER BY search_id,item_id"
    try:
        return db.execute(query).df()
    finally:
        db.close()


def load_training(day: int, columns: list[str], sample: int, positive_only: bool):
    # Day is a group-constant partition. Concatenation keeps every search contiguous.
    blocks=[load_day(d,["search_id","target"]+columns,sample,positive_only) for d in training_days(day)]
    df=pd.concat(blocks,ignore_index=True)
    del blocks
    groups=df.pop("search_id")
    sizes=groups.groupby(groups,sort=False).size().to_numpy()
    if len(sizes)!=np.count_nonzero(groups.ne(groups.shift()).fillna(True)):
        raise ValueError("Noncontiguous group")
    y=df.pop("target").to_numpy(dtype=np.int8)
    return df.astype("float32",copy=False),y,sizes
