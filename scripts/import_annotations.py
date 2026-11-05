import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs", nargs="+")
    p.add_argument("--out", default="data/benchmark/judgements.csv")
    a = p.parse_args()
    votes = {}
    pairs = defaultdict(list)
    for path in a.inputs:
        with open(path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if not r.get("annotator_id", "").startswith("ann_") or int(r["relevance"]) not in range(4):
                    raise ValueError("Invalid annotation")
                key = (r["query_id"], r["poi_id"], r["annotator_id"])
                if key in votes and votes[key]["relevance"] != r["relevance"]:
                    raise ValueError("Conflicting repeated vote")
                votes[key] = {k: r[k] for k in ["query_id", "poi_id", "relevance", "annotator_id"]}
    for r in votes.values():
        pairs[(r["query_id"], r["poi_id"])].append(r)
    conflicts = [
        {"query_id": q, "poi_id": poi, "votes": v}
        for (q, poi), v in pairs.items()
        if len({r["relevance"] for r in v}) > 1
    ]
    Path("reports/annotation_conflicts.json").write_text(
        json.dumps(conflicts, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n"
    )
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f, fieldnames=["query_id", "poi_id", "relevance", "annotator_id"], lineterminator="\n"
        )
        w.writeheader()
        w.writerows(votes[k] for k in sorted(votes))
    print(
        {
            "unique_pairs": len(pairs),
            "double_labelled": sum(len(v) > 1 for v in pairs.values()),
            "conflicts": len(conflicts),
        }
    )
