import os
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("AVITO_CACHE", ROOT / "data/processed")).resolve()
RAW = Path(os.environ.get("AVITO_RAW", ROOT / "data/raw")).resolve()
REPORT = ROOT / "reports"
MODEL = ROOT / "artifacts/models"
PRED = ROOT / "artifacts/predictions"
SUB = ROOT / "submissions"
for directory in (CACHE, REPORT, MODEL, PRED, SUB):
    directory.mkdir(exist_ok=True, parents=True)


def connect():
    db = duckdb.connect()
    db.execute("SET threads=3")
    db.execute("SET memory_limit='1100MB'")
    db.execute("SET preserve_insertion_order=false")
    temp = CACHE / "temp"
    temp.mkdir(exist_ok=True)
    db.execute("SET temp_directory=?", [str(temp)])
    return db


def sqlpath(path):
    return "'" + str(path).replace("'", "''") + "'"
