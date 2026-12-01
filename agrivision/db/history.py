import sqlite3
from pathlib import Path
from datetime import datetime, timezone
import json


def initialize(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            filename TEXT NOT NULL,
            predicted_class TEXT NOT NULL,
            confidence REAL NOT NULL,
            is_confident INTEGER NOT NULL,
            top_predictions TEXT NOT NULL
        )""")


def save_prediction(path: Path, filename: str, result: dict):
    with sqlite3.connect(path) as conn:
        cursor = conn.execute("INSERT INTO predictions(created_at,filename,predicted_class,confidence,is_confident,top_predictions) VALUES(?,?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(), filename, result["predicted_class"], result["confidence"],
             int(result["is_confident"]), json.dumps(result["top_predictions"])))
        return cursor.lastrowid


def recent_predictions(path: Path, limit: int = 20):
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [{**dict(row), "is_confident": bool(row["is_confident"]),
             "top_predictions": json.loads(row["top_predictions"])} for row in rows]
