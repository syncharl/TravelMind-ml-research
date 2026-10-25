"""Safely merge adjudication decisions with the existing CSV."""

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import tempfile
from datetime import datetime, timezone

COLUMNS = ["query_id", "poi_id", "relevance", "annotator_id"]


def load(path):
    if not Path(path).exists():
        return {}
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not set(COLUMNS).issubset(reader.fieldnames or []):
            raise ValueError(f"Missing CSV columns in {path}")
        rows = {}
        for row in reader:
            key = row["query_id"], row["poi_id"]
            if not all(row.get(k, "").strip() for k in COLUMNS):
                raise ValueError(f"Incomplete row: {row}")
            if row["relevance"] not in {"0", "1", "2", "3"} or not row["annotator_id"].startswith("ann_"):
                raise ValueError(f"Invalid relevance or annotator ID: {row}")
            cleaned = {k: row[k] for k in COLUMNS}
            if key in rows and rows[key] != cleaned:
                raise ValueError(f"Conflicting rows for {key} in {path}")
            rows[key] = cleaned
        return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("decisions", help="CSV exported from adjudication HTML")
    p.add_argument("--conflicts", default="reports/annotation_conflicts.json")
    p.add_argument("--target", default="data/benchmark/adjudication.csv")
    p.add_argument("--allow-changes", action="store_true", help="Allow replacing a previously accepted grade")
    args = p.parse_args()

    known = {
        (x["query_id"], x["poi_id"]) for x in json.loads(Path(args.conflicts).read_text(encoding="utf-8"))
    }
    old, incoming = load(args.target), load(args.decisions)
    for pair, row in incoming.items():
        if pair not in known:
            raise ValueError(f"Not in current conflict report: {pair}")
        if pair in old and old[pair]["relevance"] != row["relevance"] and not args.allow_changes:
            raise ValueError(
                f"Previously accepted grade differs for {pair}; review, then use --allow-changes"
            )
    combined = dict(old)
    for pair, row in incoming.items():
        # An unchanged exported decision is not a new independent adjudication.
        # Keep its original annotator_id and avoid rewriting historical provenance.
        if pair not in old or old[pair]["relevance"] != row["relevance"]:
            combined[pair] = row
    target = Path(args.target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        shutil.copy2(target, str(target) + ".bak." + suffix)
    fd, tmp = tempfile.mkstemp(prefix=".adjudication-", suffix=".csv", dir=target.parent)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as stream:
            w = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
            w.writeheader()
            w.writerows(combined[key] for key in sorted(combined))
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    print(f"Saved {target}: {len(combined)} decisions ({len(incoming)} imported); previous file backed up")


if __name__ == "__main__":
    main()
