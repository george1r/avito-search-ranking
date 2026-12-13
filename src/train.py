"""Train one named experiment. Select boosting rounds with the exact validation metric."""
import argparse
import csv
import json
import logging
import time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier, CatBoostRegressor, CatBoostRanker, Pool
from src.paths import MODEL, PRED, REPORT, ROOT
from src.validation import features, load_day, load_training, training_days
from src.features import KEY
from src.metrics import RankingMetric

SEED=271
CONFIG={
    "cat_reg":("RMSE","raw","Pointwise expected linear relevance"),
    "cat_rank":("QuerySoftMax","raw","Listwise supervision on complete searches"),
    "cat_multi_weight":("MultiClass","raw","Moderate contact upweighting with posterior prior correction"),
    "cat_multi":("MultiClass","raw","Probability-weighted class gain"),
    "binary_any":("binary","raw","Probability of any positive action"),
    "binary_contact":("binary","raw","Contact propensity may differ from click propensity"),
    "lgb_raw":("lambdarank","raw","Linear-gain LambdaMART on the supplied fields"),
    "lgb_ctx":("lambdarank","ctx","Relative price, age, pctr and candidate competition"),
    "lgb_noth":("lambdarank","no_text","Explicit user recency and interactions"),
    "lgb_full":("lambdarank","full","Lexical and character matches add relevance"),
    "lgb_nouser":("lambdarank","no_user","Sensitivity to frozen user history"),
    "norm_active":("regression","full","Normalized relevance, active searches and equal total group weight"),
    "norm_active_ir":("regression","ir","IDF retrieval on normalized relevance and equal-weight searches"),
    "norm_reg":("regression","full","Regression on relevance / ideal DCG"),
    "lgb_reg":("regression","full","Pointwise gain on rich features"),
    "lgb_ir":("lambdarank","ir","Within-search TF-IDF and BM25 on visible candidates"),
    "cat_pair":("PairLogit","full","Pairwise preferences on visible candidate lists"),
    "cat_weighted":("RMSE","full","Equal total regression weight per search"),
    "cat_ir":("QuerySoftMax","ir","Longer listwise model with within-search retrieval"),
    "cat_ir_nohistory":("QuerySoftMax","ir_nohistory","Rank using retrieval and context without view history"),
    "cat_full":("QuerySoftMax","full","Listwise loss on engineered features"),
    "lgb_top10":("lambdarank","full","Truncate LambdaMART at 10 rather than 13"),
    "lgb_nonorm":("lambdarank","full","Sensitivity to lambda normalization"),
    "lgb_all":("lambdarank","full","Include zero-action queries in ranker training"),
}
FIELDS="experiment_id experiment_name hypothesis model feature_set validation_scheme random_seed hyperparameters ndcg_at_10 fold_scores absolute_improvement relative_improvement training_time inference_time observations artifact_path experiment_status".split()


def record(name,day,score,base,params,fit_seconds,infer_seconds,artifact,notes,model=None,fset=None,hypothesis=None):
    if name in CONFIG:
        model,fset,hypothesis=CONFIG[name]
    values=[f"{name}_d{day}",name,hypothesis or name,model or name,fset or "",f"train day <= {day-2}; evaluation day {day}",
            SEED,json.dumps(params,ensure_ascii=False),score,json.dumps({str(day):score}),score-base,(score/base-1) if base else None,
            fit_seconds,infer_seconds,notes,str(Path(artifact).relative_to(ROOT)),"completed"]
    out=REPORT/"experiments.csv"
    records=[]
    if out.exists():
        with out.open() as f: records=[r for r in csv.DictReader(f) if r["experiment_id"]!=values[0]]
    with out.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS);writer.writeheader();writer.writerows(records);writer.writerow(dict(zip(FIELDS,values)))


def log_pctr(day: int):
    val=load_day(day,KEY+["target","pctr"])
    metric=RankingMetric(val.search_id,val.item_id,val.target)
    start=time.monotonic(); pred=val.pctr.to_numpy(); inf=time.monotonic()-start
    score=metric(pred); path=PRED/f"pctr_d{day}.npy";np.save(path,pred)
    record("pctr",day,score,score,{},0,inf,path,f"{len(val)} rows, {int((metric.idcg>0).sum())} scored searches",fset="pctr")
    print("pctr",day,score,flush=True)
    return score


def encode_categories(df, mapping):
    # Integer indices are nominal: LightGBM receives categorical_feature and CatBoost
    # receives one-hot fields. Mapping is fit exclusively on the training prefix.
    for col,levels in mapping.items():
        df[col]=df[col].map({level:i for i,level in enumerate(levels)}).fillna(-1).astype("float32")
    return df


def cat_matrix(df,mapping):
    one_hot={}
    for col,levels in mapping.items():
        for i in range(min(25,len(levels))):
            one_hot[f"{col}_is_{i}"]=(df[col]==i).astype("float32")
    return pd.concat([df.drop(columns=list(mapping)),pd.DataFrame(one_hot,index=df.index)],axis=1)


def predict(model,x,kind,iterations=None):
    if kind=="MultiClass":
        prob=model.predict_proba(x,ntree_end=iterations or 0,thread_count=4)
        weights=model.get_all_params().get("class_weights")
        if weights:
            prob=prob/np.asarray(weights,dtype=float)
            prob=prob/prob.sum(axis=1,keepdims=True)
        return prob @ np.asarray(model.classes_,dtype=float)
    if kind in ("RMSE","QuerySoftMax","PairLogit"):
        return model.predict(x,ntree_end=iterations or 0,thread_count=4)
    return model.predict(x,num_iteration=iterations,num_threads=4)


def fit(name: str,day: int,final: bool=False,frozen: dict|None=None,*,model_dir: Path|None=None):
    if model_dir is not None and not final:
        raise ValueError("An isolated training directory requires a fit without evaluation")
    kind,fset,_=CONFIG[name]
    cols=features(fset)
    grouped=kind in ("lambdarank","QuerySoftMax","PairLogit")
    sample=1 if grouped and name!="lgb_all" else 2
    if name=="lgb_all": sample=1
    positive_only=(grouped and name!="lgb_all") or name.startswith("norm_active")
    if positive_only: sample=1
    x,y,sizes=load_training(day,cols,sample,positive_only)
    mapping={col:x[col].value_counts().index.astype(int).tolist() for col in ("category","location_id")}
    encode_categories(x,mapping)
    cat=kind in ("RMSE","QuerySoftMax","MultiClass","PairLogit")
    if cat: x=cat_matrix(x,mapping)
    cap=240 if name=="cat_ir" else (180 if name=="cat_weighted" else (100 if cat else 160))
    fixed=(frozen or {}).get("rounds")
    early_curve={}
    if not final:
        val=load_day(day,KEY+["target"]+cols)
        metric=RankingMetric(val.search_id,val.item_id,val.target)
        base=metric(val.pctr)
        xv=encode_categories(val[cols].astype("float32").copy(),mapping)
        if cat: xv=cat_matrix(xv,mapping)
        del val
    start=time.monotonic()
    if cat:
        params=dict(loss_function=kind,iterations=fixed or cap,learning_rate=.075,depth=6,random_seed=SEED,
                    thread_count=4,verbose=False,allow_writing_files=False,border_count=64,l2_leaf_reg=6)
        if name=="cat_multi_weight": params["class_weights"]=[1.,1.,3.]
        if kind=="PairLogit": params["loss_function"]="PairLogit:max_pairs=40"
        cls={"PairLogit":CatBoostRanker,"MultiClass":CatBoostClassifier,"QuerySoftMax":CatBoostRanker,"RMSE":CatBoostRegressor}[kind]
        model=cls(**params)
        group=np.repeat(np.arange(len(sizes)),sizes) if grouped else None
        weights=np.repeat(sizes.mean()/sizes,sizes) if name=="cat_weighted" else None
        pool=Pool(x,y,group_id=group,weight=weights)
        model.fit(pool)
        del pool
    else:
        params=dict(objective=kind,learning_rate=.065,num_leaves=31,min_data_in_leaf=125,lambda_l2=5,
            feature_fraction=.88,max_bin=63,verbosity=-1,num_threads=4,deterministic=True,force_col_wise=True,seed=SEED,metric="None")
        label=y
        if grouped: params.update(label_gain=[0,1,2,3],lambdarank_truncation_level=13,lambdarank_norm=True,ndcg_eval_at=[10])
        if name=="lgb_nonorm": params["lambdarank_norm"]=False
        if name=="lgb_top10": params["lambdarank_truncation_level"]=10
        if name=="binary_any": label=(y>0).astype(int)
        if name=="binary_contact": label=(y==3).astype(int)
        if name=="norm_reg" or name.startswith("norm_active"):
            starts=np.r_[0,sizes.cumsum()[:-1]]
            pos=np.add.reduceat((y>0).astype(int),starts); contact=np.add.reduceat((y==3).astype(int),starts)
            sums=np.r_[0,np.cumsum(1/np.log2(2+np.arange(10)))]
            idcg=sums[pos.clip(max=10)]+2*sums[contact.clip(max=10)]
            label=y/np.repeat(np.where(idcg>0,idcg,1),sizes)
        weights=np.repeat(sizes.mean()/sizes,sizes) if name.startswith("norm_active") else None
        pool=lgb.Dataset(x,label=label,weight=weights,group=sizes if grouped else None,categorical_feature=["category","location_id"])
        callbacks=[]
        if not final and fixed is None:
            def check(env):
                total=env.iteration+1
                if total%20: return
                s=metric(predict(env.model,xv,kind,total))
                early_curve[total]=s
                best=max(early_curve,key=early_curve.get)
                if total-best>=60:
                    raise lgb.callback.EarlyStopException(best-1,[])
            check.order=30
            callbacks=[check]
        model=lgb.train(params,pool,num_boost_round=fixed or cap,callbacks=callbacks)
    train_time=time.monotonic()-start
    del x
    if not final and fixed is None:
        if cat:
            for n in range(20,cap+1,20): early_curve[n]=metric(predict(model,xv,kind,n))
        best=max(early_curve,key=early_curve.get)
    else:
        best=fixed or cap
    if cat:
        if best<model.tree_count_: model.shrink(best)
    label="final" if final else f"d{day}"
    stem=f"{name}_{label}"
    directory = MODEL if model_dir is None else model_dir
    directory.mkdir(parents=True, exist_ok=True)
    path=directory/(stem+(".cbm" if cat else ".txt"))
    if cat: model.save_model(path)
    else: model.save_model(str(path),num_iteration=best)
    manifest=dict(name=name,kind=kind,feature_set=fset,columns=cols,levels=mapping,model=path.name,rounds=best,
                  params=params,seed=SEED,sample_modulus=sample,positive_only=positive_only,
                  training_days=training_days(day),rows=len(y),searches=len(sizes),training_seconds=train_time)
    (directory/(stem+".json")).write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    if not final:
        ts=time.monotonic(); pred=predict(model,xv,kind,best); inf=time.monotonic()-ts
        score=metric(pred);predpath=PRED/(stem+".npy");np.save(predpath,pred)
        record(name,day,score,base,dict(params,rounds=best),train_time,inf,predpath,
               f"rows={len(y)}, searches={len(sizes)}, checkpoint curve={early_curve}; model={path.name}")
        print(stem,score,"rounds",best,"sec",round(train_time,1),flush=True)
    return manifest


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--day",type=int,default=3);p.add_argument("names",nargs="+",choices=["pctr",*CONFIG])
    args=p.parse_args()
    for name in args.names:
        if name=="pctr": log_pctr(args.day)
        else: fit(name,args.day)
