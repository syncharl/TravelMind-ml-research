import json
from pathlib import Path
import sqlite3


class EventStore:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = str(path)
        with self.connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS events (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")

    def connect(self):
        return sqlite3.connect(self.path)

    def save_run(self, response, profile_hash):
        payload = response.model_dump(mode="json")
        payload["profile_sha256"] = profile_hash
        with self.connect() as db:
            db.execute(
                "INSERT INTO runs VALUES (?,?)",
                (response.recommendation_run_id, json.dumps(payload, sort_keys=True)),
            )

    def add(self, event):
        payload = event.model_dump_json()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute("SELECT payload FROM events WHERE id=?", (event.event_id,)).fetchone()
            if old:
                if json.loads(old[0]) != json.loads(payload):
                    raise ValueError("event_id already exists with a different payload")
                return False
            run = db.execute("SELECT payload FROM runs WHERE id=?", (event.recommendation_run_id,)).fetchone()
            if not run:
                raise ValueError("Unknown recommendation_run_id")
            run = json.loads(run[0])
            if run["model_version"] != event.model_version or not any(
                p["poi_id"] == event.poi_id and p["rank"] == event.rank for p in run["items"]
            ):
                raise ValueError("Event does not match recommendation run")
            db.execute("INSERT INTO events VALUES (?,?)", (event.event_id, payload))
        return True

    def events(self):
        with self.connect() as db:
            return [json.loads(row[0]) for row in db.execute("SELECT payload FROM events ORDER BY id")]
