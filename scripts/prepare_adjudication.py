"""Create a standalone, offline conflict-adjudication page.

Run from the TravelMind repository root.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conflicts", default="reports/annotation_conflicts.json")
    parser.add_argument("--profiles", default="data/benchmark/profiles.csv")
    parser.add_argument("--pois", default="data/final/pois.csv")
    parser.add_argument("--existing", default="data/benchmark/adjudication.csv")
    parser.add_argument("--template", default="docs/research/adjudication-template.html")
    parser.add_argument("--out", default="data/annotation/adjudication.html")
    args = parser.parse_args()

    conflicts = json.loads(Path(args.conflicts).read_text(encoding="utf-8"))
    profiles = {x["query_id"]: x for x in read_csv(args.profiles)}
    pois = {x["poi_id"]: x for x in read_csv(args.pois)}
    decisions = {}
    if Path(args.existing).exists():
        for row in read_csv(args.existing):
            decisions[(row["query_id"], row["poi_id"])] = row["relevance"]

    cases = []
    for row in conflicts:
        query_id, poi_id = row["query_id"], row["poi_id"]
        if query_id not in profiles or poi_id not in pois:
            raise ValueError(f"Unknown profile/POI in conflict: {query_id}, {poi_id}")
        profile = dict(profiles[query_id])
        for field in ("interests", "avoid_tags"):
            profile[field] = json.loads(profile.get(field) or "[]")
        poi = dict(pois[poi_id])
        poi["tags"] = json.loads(poi.get("tags") or "[]")
        cases.append(
            {
                "query_id": query_id,
                "poi_id": poi_id,
                "profile": profile,
                "poi": poi,
                "votes": row["votes"],
                "existing": decisions.get((query_id, poi_id)),
            }
        )
    cases.sort(key=lambda case: (case["query_id"], case["poi_id"]))
    payload = json.dumps(cases, ensure_ascii=False).replace("<", "\\u003c")
    fingerprint = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    template = Path(args.template).read_text(encoding="utf-8")
    if "__CASE_DATA__" not in template or "__DATA_KEY__" not in template:
        raise ValueError("Invalid HTML template")
    document = template.replace("__CASE_DATA__", payload).replace("__DATA_KEY__", fingerprint)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(document, encoding="utf-8")
    print(
        f"Created {output}: {len(cases)} conflicts, {sum(x['existing'] is not None for x in cases)} already resolved"
    )


if __name__ == "__main__":
    main()
