"""Copy the organizer CSV files to Parquet partitions by search day."""
from contextlib import closing

from src.paths import CACHE, RAW, connect, sqlpath

CANDIDATE_TYPES = "{'search_id':'VARCHAR','item_id':'VARCHAR','query':'VARCHAR','title':'VARCHAR'}"


def prepare():
    partitions = {}
    with closing(connect()) as db:
        for split in ("train", "test"):
            raw_csv = sqlpath(RAW / f"{split}.csv.gz")
            destination = CACHE / split
            destination.mkdir(exist_ok=True)
            ready = destination / "_ready"

            # Predictions join on both candidate keys, so CSV row order is irrelevant here.
            if not ready.exists():
                db.execute(f"""
                    COPY (
                        SELECT * FROM read_csv({raw_csv}, types={CANDIDATE_TYPES}, parallel=false)
                    ) TO {sqlpath(destination)}
                    (FORMAT PARQUET, PARTITION_BY(day), OVERWRITE_OR_IGNORE true)
                """)

            files = sqlpath(destination / "day=*/*.parquet")
            partitions[split] = files
            crosses_days = db.execute(f"""
                SELECT EXISTS (
                    SELECT 1 FROM read_parquet({files}) GROUP BY search_id HAVING min(day) <> max(day)
                )
            """).fetchone()[0]
            if crosses_days:
                raise ValueError(f"A search crosses day boundaries in {split}")
            if not ready.exists():
                ready.touch()
            counts = db.execute(f"""
                SELECT day, count(*), count(DISTINCT search_id)
                FROM read_parquet({files}) GROUP BY day ORDER BY day
            """).fetchall()
            print(split, counts, flush=True)

        overlaps = db.execute(f"""
            SELECT EXISTS (
                SELECT search_id FROM read_parquet({partitions["train"]})
                INTERSECT
                SELECT search_id FROM read_parquet({partitions["test"]})
            )
        """).fetchone()[0]
        if overlaps:
            raise ValueError("A search is present in both train and test")


if __name__ == "__main__":
    prepare()
