"""Lossless columnar copy and ordered, day-local candidate tables."""
from src.paths import CACHE, RAW, connect, sqlpath

def prepare():
    db = connect()
    for part in ("train", "test"):
        source = sqlpath(RAW / f"{part}.csv.gz")
        dest = CACHE / part
        dest.mkdir(exist_ok=True)
        typ = "{'search_id':'VARCHAR','item_id':'VARCHAR','query':'VARCHAR','title':'VARCHAR'}"
        # Files are not needed in original order: all predictions join on both keys.
        if not (dest / "_ready").exists():
            db.execute(f"""COPY (SELECT * FROM read_csv({source}, types={typ}, parallel=false))
                          TO {sqlpath(dest)} (FORMAT PARQUET, PARTITION_BY(day), OVERWRITE_OR_IGNORE true)""")
            (dest / "_ready").touch()
        files = sqlpath(dest / "day=*/*.parquet")
        print(part, db.execute(f"""SELECT day, count(*), count(distinct search_id)
              FROM read_parquet({files}) GROUP BY day ORDER BY day""").fetchall(), flush=True)
        bad = db.execute(f"""SELECT EXISTS (SELECT 1 FROM read_parquet({files})
                             GROUP BY search_id HAVING min(day)<>max(day))""").fetchone()[0]
        if bad:
            raise ValueError("A search crosses day boundaries")
    train, test = [sqlpath(CACHE / p / "day=*/*.parquet") for p in ("train","test")]
    assert not db.execute(f"""SELECT EXISTS (SELECT search_id FROM read_parquet({train})
        INTERSECT SELECT search_id FROM read_parquet({test}))""").fetchone()[0]

if __name__ == "__main__":
    prepare()
