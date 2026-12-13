"""Small fixed blend menu, secondary temporal check and frozen final evaluation."""
import json
import time
import numpy as np
import pandas as pd
from src.paths import REPORT,MODEL,PRED,ROOT
from src.train import CONFIG,fit,record,log_pctr
from src.metrics import RankingMetric
from src.features import KEY
from src.validation import load_day
from src.history import prior

CONF=ROOT/"configs/best_model.json"

def manifest(name,day):
    return json.loads((MODEL/f"{name}_d{day}.json").read_text())

def normalize(scores,groups,mode):
    s=pd.Series(np.asarray(scores,dtype=float))
    gb=s.groupby(np.asarray(groups),sort=False)
    if mode=="rank":
        return gb.rank(pct=True).to_numpy()
    if mode=="z":
        return ((s-gb.transform("mean"))/gb.transform("std").replace(0,np.nan)).fillna(0).to_numpy()
    return s.to_numpy()

def combine(spec,groups,pred,history=None):
    total=np.zeros(len(groups))
    for name,w in spec["models"].items():
        total+=w*normalize(pred[name],groups,spec["mode"])
    if spec.get("history",0):
        total+=spec["history"]*(history.item_lift.to_numpy()+history.pair_lift.to_numpy())/2
    return total

def compare(day,specs,names,write=True):
    val=load_day(day,KEY+["target","pctr"])
    metric=RankingMetric(val.search_id,val.item_id,val.target)
    base=metric(val.pctr)
    preds={name:np.load(PRED/f"{name}_d{day}.npy") for name in names}
    h=None
    if any(s.get("history",0) for s in specs.values()):
        h=prior(day,day-2)
        assert val[KEY].equals(h[KEY])
    rows={}
    for name,spec in specs.items():
        start=time.monotonic(); scores=combine(spec,val.search_id,preds,h); sec=time.monotonic()-start
        rows[name]=metric(scores)
        if write and name not in CONFIG:
            path=PRED/f"{name}_d{day}.npy";np.save(path,scores)
            record(name,day,rows[name],base,spec,0,sec,path,"Combination of saved, aligned component scores",
                   model="blend",fset="component models",hypothesis="Complementary objectives or historical popularity")
    return rows

def select():
    # Normalized-target extensions follow the first pointwise development results.
    for name in ("cat_ir","norm_active","norm_active_ir","cat_multi_weight","lgb_top10","lgb_nonorm"):
        if not (PRED/f"{name}_d3.npy").exists():
            fit(name,3)
    log=pd.read_csv(REPORT/"experiments.csv")
    completed=log[log.experiment_status=="completed"]
    scores=completed[completed.experiment_id.str.endswith("_d3")].set_index("experiment_name").ndcg_at_10
    # Only shortlisted components need replay on the earlier fold.
    rank=max([n for n in scores.index if n.startswith("lgb_") and n!="lgb_reg"],key=scores.get)
    point=max(["norm_reg","lgb_reg","cat_reg","cat_multi","cat_multi_weight","cat_weighted","norm_active","norm_active_ir"],key=scores.get)
    cat=max(["cat_rank","cat_full","cat_pair","cat_ir"],key=scores.get)
    second_cat=max([n for n in ("cat_rank","cat_pair","cat_full","cat_ir") if n!=cat],key=scores.get)
    names=list(dict.fromkeys([rank,point,cat,second_cat]))
    specs={n:{"models":{n:1.0},"mode":"raw"} for n in names}
    for mode in ("z","rank"):
        for w in (.5,.75):
            specs[f"rank_point_{mode}_{int(w*100)}"]={"models":{rank:w,point:1-w},"mode":mode}
    for w in (.5,.75):
        specs[f"cat_point_z_{int(w*100)}"]={"models":{cat:w,point:1-w},"mode":"z"}
    for w in (.5,.75):
        specs[f"two_cat_z_{int(w*100)}"]={"models":{cat:w,second_cat:1-w},"mode":"z"}
    specs["three_z"]={"models":{rank:.5,point:.25,cat:.25},"mode":"z"}
    strongest=max(names,key=scores.get)
    specs["rank_history"]={"models":{strongest:1.},"mode":"z","history":.12}
    # Binary combination is a baseline; binary component scores were validated individually.
    binary={"two_binary":{"models":{"binary_any":1.,"binary_contact":2.},"mode":"raw"}}
    compare(3,binary,["binary_any","binary_contact"])
    compare(3,{"binary_contact_x4":{"models":{"binary_any":1.,"binary_contact":4.},"mode":"raw"}},["binary_any","binary_contact"])
    scores3=compare(3,specs,names)
    log_pctr(2)
    for name in names:
        if not (PRED/f"{name}_d2.npy").exists(): fit(name,2,frozen=manifest(name,3))
    scores2=compare(2,specs,names)
    tab=pd.DataFrame({"day2":scores2,"day3":scores3})
    tab["mean_days"]=tab.mean(axis=1)
    best=tab.mean_days.idxmax()
    # Reserve candidate uses one model and a different score/order.
    alt=max([n for n in names if n!=best],key=tab.mean_days.get)
    result={"primary":best,"alternative":alt,"candidates":{key:specs[key] for key in [best,alt]},
            "rounds":{n:manifest(n,3)["rounds"] for n in names},"selection":"equal mean of day 2 and day 3 macro NDCG"}
    tab.sort_values("mean_days",ascending=False).to_csv(REPORT/"selection.csv",index_label="candidate")
    CONF.parent.mkdir(exist_ok=True)
    CONF.write_text(json.dumps(result,indent=2))
    print("Frozen selection",result,flush=True)
    return result

def holdout():
    config=json.loads(CONF.read_text())
    specs=config["candidates"]
    components=set(n for s in specs.values() for n in s["models"])
    log_pctr(4)
    for n in sorted(components):
        if not (PRED/f"{n}_d4.npy").exists(): fit(n,4,frozen=manifest(n,3))
    scores=compare(4,specs,components)
    print("Holdout",scores,flush=True)

if __name__=="__main__":
    select()
    holdout()
