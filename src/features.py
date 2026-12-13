"""Candidate-only features. All transformations fit within one complete search."""
import argparse
import logging
import re
import unicodedata
from functools import lru_cache

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from src.paths import CACHE, connect, sqlpath

KEY = ["search_id", "item_id"]
USER = ["user_known", "user_history_present", "user_views_7d", "user_item_views_7d",
        "user_logcat_views_7d", "user_item_hours_since_view", "user_logcat_view_share_7d",
        "user_logcat_hours_since_view", "user_logcat_median_view_price_7d", "price_vs_user_logcat_median_7d"]
RAW_FEATURES = ["pctr","price","item_age_days","category","location_id"] + USER
TOKEN = re.compile(r"[a-zа-я]+|\d+|[^\W\d_]+", re.I)


@lru_cache(maxsize=18000)
def tokenize(text: str):
    words = TOKEN.findall(unicodedata.normalize("NFKC", text.lower().replace("ё","е").replace("[скрыто]"," ")))
    normalized = " ".join(words)
    terms = set(words)
    stems = {word[:4] for word in terms}
    chars = {normalized[i:i+3] for i in range(len(normalized)-2)}
    digits = {word for word in terms if word.isdigit()}
    return normalized, words, terms, stems, chars, digits


TEXT = ["q_words","t_words","q_len","t_len","q_missing","t_missing","t_redacted","exact","substring",
        "common","coverage","jaccard","dice","overlap","stem_coverage","char_cos","edit_ratio","first_word",
        "num_match","num_missing","num_extra","latin_overlap"]


def text_pair(query: str, title: str):
    q, qw, qt, qs, qc, qd = tokenize(query)
    t, tw, tt, ts, tc, td = tokenize(title)
    common = len(qt & tt)
    return (len(qw),len(tw),len(q),len(t),not q,not t,"[скрыто]" in title,
            bool(q and q==t),bool(q and q in t),common,common/max(len(qt),1),
            common/max(len(qt)+len(tt)-common,1),2*common/max(len(qt)+len(tt),1),
            common/max(min(len(qt),len(tt)),1),len(qs&ts)/max(len(qs),1),
            len(qc&tc)/max((len(qc)*len(tc))**.5,1),fuzz.ratio(q,t)/100 if q and t else 0,
            bool(qw and tw and qw[0]==tw[0]),len(qd&td),len(qd-td),len(td-qd),
            sum(word.isascii() and word.isalpha() for word in qt&tt))


def feature_block(df: pd.DataFrame) -> pd.DataFrame:
    df = df.reset_index(drop=True)
    ids = df.search_id
    by = df.groupby("search_id", sort=False)
    n = by["item_id"].transform("size")
    feats = {c:df[c] for c in RAW_FEATURES}
    numeric = {}
    p = df.pctr
    price = df.price.where(df.price >= 0)
    logprice = np.log1p(price)
    age = df.item_age_days.where(df.item_age_days >= 0)
    numeric.update(log_price=logprice,invalid_price=df.price.isna() | (df.price < 0),
                   zero_price=df.price==0,log_age=np.log1p(age),size=n,
                   nloc=by.location_id.transform("nunique"),nprice=by.price.transform("nunique"),
                   loc_share=df.groupby(["search_id","location_id"],sort=False).item_id.transform("size")/n,
                   log_pctr=np.log(p.clip(lower=1e-8)),logit=np.log(p.clip(1e-7,1-1e-7)/(1-p.clip(1e-7,1-1e-7))))
    for name, val in [("p",p),("price",price),("age",age)]:
        group = val.groupby(ids,sort=False)
        avg, high, med, sd = (group.transform(k) for k in ("mean","max","median","std"))
        rank = group.rank(ascending=(name!="p"), method="average")
        numeric.update({name+"_rank":rank,name+"_pct":rank/n,name+"_avg":avg,name+"_med":med,
                        name+"_sd":sd,name+"_dmean":val-avg,name+"_z":(val-avg)/sd.replace(0,np.nan),
                        name+"_ratio_med":val/med.replace(0,np.nan)})
        if name=="p":
            tmp=df[["search_id","pctr"]].sort_values(["search_id","pctr"],ascending=[True,False])
            neighbors=tmp.groupby("search_id",sort=False).pctr
            numeric.update(p_high=high,p_dmax=p-high,p_ratio_max=p/high,p_ratio_avg=p/avg,
                           p_prev=(neighbors.shift(1)-tmp.pctr).reindex(df.index),
                           p_next=(tmp.pctr-neighbors.shift(-1)).reindex(df.index),
                           p_concentration=high/(avg*n))
        if name=="price":
            low=group.transform("min")
            numeric.update(price_ratio_min=price/low.replace(0,np.nan),price_ratio_avg=price/avg.replace(0,np.nan))
    numeric.update(p_price=p*logprice,p_age=p*np.log1p(age))
    history = dict(repeat_view=df.user_item_views_7d>0,
                   item_share=df.user_item_views_7d/df.user_views_7d.replace(0,np.nan),
                   views_per_day=df.user_views_7d/7,
                   item_recency=np.exp(-df.user_item_hours_since_view/24),
                   cat_recency=np.exp(-df.user_logcat_hours_since_view/24),
                   price_delta=np.abs(df.price_vs_user_logcat_median_7d),
                   p_interest=p*df.user_logcat_view_share_7d)
    q = df["query"].fillna("")
    t = df.title.fillna("")
    txt = pd.DataFrame.from_records((text_pair(a,b) for a,b in zip(q,t)), columns=TEXT)
    for name in ("char_cos","coverage","edit_ratio"):
        value=txt[name]
        gg=value.groupby(ids,sort=False)
        txt[name+"_pct"]=gg.rank(pct=True)
        txt[name+"_dmax"]=value-gg.transform("max")
        txt[name+"_mean"]=gg.transform("mean")
    txt["missing_share"]=txt.t_missing.astype(float).groupby(ids,sort=False).transform("mean")
    txt["sim_price"]=txt.char_cos*logprice
    txt["sim_pctr"]=txt.char_cos*p
    history["sim_interest"]=txt.char_cos*df.user_logcat_view_share_7d
    all_num=pd.concat([pd.DataFrame(feats), pd.DataFrame(numeric).add_prefix("ctx_"),
                       pd.DataFrame(history).add_prefix("usr_"), txt.add_prefix("txt_")],axis=1)
    meta = df[KEY + ["day"] + (["target"] if "target" in df else [])]
    return pd.concat([meta,all_num.replace([np.inf,-np.inf],np.nan).astype("float32")],axis=1)


def build():
    db=connect()
    dest=CACHE/"features"
    dest.mkdir(exist_ok=True)
    for part in ("train","test"):
        for daydir in sorted((CACHE/part).glob("day=*"), key=lambda x:int(x.name[4:])):
            day=int(daydir.name[4:])
            path=dest/f"{day:02d}.parquet"
            if path.exists():
                continue
            data=db.execute(f"SELECT * FROM read_parquet({sqlpath(daydir/'*.parquet')}) ORDER BY search_id,item_id").df()
            if data[KEY].isna().any().any() or data.duplicated(KEY).any():
                raise ValueError("Invalid candidate key")
            # Move candidate-block end to next search boundary.
            import pyarrow as pa
            import pyarrow.parquet as pq
            writer=None
            start=0
            try:
                while start<len(data):
                    end=min(start+40000,len(data))
                    while end<len(data) and data.search_id.iat[end]==data.search_id.iat[end-1]:
                        end+=1
                    table=pa.Table.from_pandas(feature_block(data.iloc[start:end]),preserve_index=False)
                    if writer is None:
                        writer=pq.ParquetWriter(str(path)+".tmp",table.schema,compression="zstd")
                    writer.write_table(table)
                    start=end
            finally:
                if writer: writer.close()
            (path.parent/(path.name+".tmp")).replace(path)
            logging.info("Prepared day %d (%d rows)",day,len(data))


if __name__=="__main__":
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(message)s")
    build()
