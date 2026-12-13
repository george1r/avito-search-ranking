"""BM25 and TF-IDF from documents already available in the current result set."""
import math
from collections import Counter
import logging
import numpy as np
import pandas as pd
from src.paths import CACHE,connect,sqlpath
from src.features import tokenize, KEY

IR=["ir_bm25","ir_word_tfidf","ir_char_tfidf","ir_rare_coverage","ir_bm25_percentile"]


def relevance(query, titles):
    docs=[tokenize(x) for x in titles]
    n=len(docs)
    words=Counter(w for d in docs for w in d[2])
    chars=Counter(w for d in docs for w in d[4])
    avglen=max(sum(len(d[1]) for d in docs)/n,1)
    def weights(freq):
        return {w:math.log1p((n-v+.5)/(v+.5)) for w,v in freq.items()}
    w_idf,c_idf=weights(words),weights(chars)
    q=tokenize(query)
    unknown=math.log1p((n+.5)/.5)
    def cosine(left,right,idf):
        dot=sum(idf[w]**2 for w in left & right)
        norm=sum(idf.get(w,unknown)**2 for w in left)*sum(idf[w]**2 for w in right)
        return dot/math.sqrt(norm) if norm else 0
    qmass=sum(w_idf.get(w,unknown) for w in q[2])
    out=[]
    for d in docs:
        count=Counter(d[1]); common=q[2]&d[2]
        sat=1.2*(.25+.75*len(d[1])/avglen)
        bm=sum(w_idf[w]*count[w]*2.2/(count[w]+sat) for w in common)
        out.append((bm,cosine(q[2],d[2],w_idf),cosine(q[4],d[4],c_idf),
                    sum(w_idf[w] for w in common)/qmass if qmass else 0))
    arr=np.array(out,dtype=np.float32)
    return np.column_stack((arr,pd.Series(arr[:,0]).rank(pct=True).to_numpy(dtype=np.float32)))


def build():
    db=connect()
    dest=CACHE/"ir";dest.mkdir(exist_ok=True)
    for part in ("train","test"):
        for d in sorted((CACHE/part).glob("day=*"),key=lambda x:int(x.name[4:])):
            out=dest/f"{int(d.name[4:]):02d}.parquet"
            if out.exists(): continue
            df=db.execute(f"""SELECT search_id,item_id,coalesce(query,'') q,coalesce(title,'') t
                FROM read_parquet({sqlpath(d/'*.parquet')}) ORDER BY search_id,item_id""").df()
            result=np.zeros((len(df),len(IR)),np.float32)
            for _,g in df.groupby("search_id",sort=False):
                # Query can be missing on individual rows of a search.
                for raw,ix in g.groupby("q",sort=False).groups.items():
                    if len(ix)==len(g): result[ix]=relevance(raw,g.t)
                    else:
                        all_scores=relevance(raw,g.t)
                        result[ix]=all_scores[np.asarray(ix)-g.index[0]]
            pd.concat([df[KEY],pd.DataFrame(result,columns=IR)],axis=1).to_parquet(str(out)+".tmp",index=False)
            (out.parent/(out.name+".tmp")).replace(out)
            logging.info("Prepared %s",out.name)

if __name__=="__main__":
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(message)s")
    build()
