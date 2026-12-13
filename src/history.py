"""Empirical-Bayes item and query/item history at the start of an evaluation block."""
import numpy as np
from src.paths import CACHE,connect,sqlpath

def prior(day: int, cutoff: int):
    if cutoff>day-2:
        raise ValueError("A full label-maturity day is required")
    part="train" if day<8 else "test"
    source=sqlpath(CACHE/"train/day=*/*.parquet")
    current=sqlpath(CACHE/part/f"day={day}/*.parquet")
    db=connect()
    # Float log-odds multiplier from smoothed observed versus expected gain.
    # The denominator uses only past counts, with a global past-only prior.
    data=db.execute(f"""WITH hist AS (SELECT item_id,query,target FROM read_parquet({source}) WHERE day<={int(cutoff)}),
      prior AS (SELECT avg(target) mu FROM hist),
      items AS (SELECT item_id, count(*) n,sum(target) gain FROM hist GROUP BY 1),
      pairs AS (SELECT query,item_id, count(*) n,sum(target) gain FROM hist GROUP BY 1,2)
      SELECT t.search_id,t.item_id,coalesce(i.n,0) item_n,coalesce(q.n,0) pair_n,
        ln((coalesce(i.gain,0)+8*mu)/((coalesce(i.n,0)+8)*mu)) item_lift,
        ln((coalesce(q.gain,0)+8*mu)/((coalesce(q.n,0)+8)*mu)) pair_lift
      FROM read_parquet({current}) t CROSS JOIN prior
      LEFT JOIN items i USING(item_id) LEFT JOIN pairs q ON q.item_id=t.item_id AND q.query=t.query
      ORDER BY t.search_id,t.item_id""").df()
    db.close()
    return data
