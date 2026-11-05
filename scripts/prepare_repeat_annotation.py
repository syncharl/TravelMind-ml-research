
"""Generate a blind, offline form for additional independent POI judgements.

Place in scripts/ and run from the TravelMind repository root:
uv run python scripts/prepare_repeat_annotation.py --dataset data/benchmarks/v1

No labels or original annotator IDs are embedded in the HTML.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/benchmarks/v1")
    parser.add_argument("--out", default="data/annotation/extra_repeat.html")
    parser.add_argument("--template", default="docs/research/annotation-template.html")
    parser.add_argument("--split", choices=("dev", "all"), default="dev")
    parser.add_argument(
        "--original-form",
        default="data/annotation/v1_missing.html",
        help="Prefer a secondary task originally assigned but not counted as independently rated",
    )
    args = parser.parse_args()
    base = Path(args.dataset)

    votes: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in read_csv(base / "judgements.csv"):
        if not row["annotator_id"].startswith("ann_"):
            raise ValueError(f"Invalid annotator_id: {row['annotator_id']}")
        votes[(row["query_id"], row["poi_id"])].add(row["annotator_id"])

    required = math.ceil(len(votes) / 5)
    actual = sum(len(annotators) >= 2 for annotators in votes.values())
    missing = max(0, required - actual)
    print(
        f"Double-labelled: {actual}/{required} required, "
        f"{len(votes)} unique pairs; shortfall: {missing}"
    )
    if missing == 0:
        print("Already enough independently double-labelled pairs; no HTML generated.")
        return

    split = json.loads((base / "split.json").read_text(encoding="utf-8"))
    dev_ids = set(split["dev"])
    selected = [
        key for key, annotators in sorted(votes.items())
        if len(annotators) == 1 and (args.split == "all" or key[0] in dev_ids)
    ]
    if len(selected) < missing:
        raise ValueError(
            f"Need {missing} singleton pairs but only "
            f"{len(selected)} available on {args.split} split"
        )

    # Prefer the originally assigned secondary task if an older generated form is available.
    # The source form exposes only profile and POI context, not the original relevance labels.
    original_form = Path(args.original_form)
    if original_form.is_file():
        source = original_form.read_text(encoding="utf-8")
        anchor = "const all="
        if anchor in source:
            try:
                original_tasks, _ = json.JSONDecoder().raw_decode(
                    source.split(anchor, 1)[1].lstrip()
                )
            except ValueError:
                original_tasks = []
            scheduled = [
                (t["query_id"], t["poi_id"]) for t in original_tasks
                if t.get("assignment") == "secondary"
            ]
            planned_singletons = [
                key for key in scheduled if key in selected
            ]
            preferred = list(dict.fromkeys(planned_singletons))
            selected = preferred + [
                key for key in selected if key not in set(preferred)
            ]
            if preferred:
                print(
                    f"Found {len(preferred)} scheduled secondary tasks "
                    f"still missing independent votes; prioritizing them"
                )

    by_profile = {
        row["query_id"]: row for row in read_csv(base / "profiles.csv")
    }
    by_poi = {
        row["poi_id"]: row for row in read_csv(base / "pois.csv")
    }
    tasks = []

    for i, (query_id, poi_id) in enumerate(selected[:missing], start=1):
        if query_id not in by_profile or poi_id not in by_poi:
            raise ValueError(
                f"Unknown query_id/poi_id: {query_id}, {poi_id}"
            )

        profile = dict(by_profile[query_id])
        profile["interests"] = json.loads(
            profile.get("interests") or "[]"
        )
        profile["avoid_tags"] = json.loads(
            profile.get("avoid_tags") or "[]"
        )

        poi = dict(by_poi[poi_id])
        poi["tags"] = json.loads(poi.get("tags") or "[]")

        tasks.append({
            "query_id": query_id,
            "poi_id": poi_id,
            "profile": profile,
            "poi": poi,
            "assignment": "primary",  # Uses the existing form's default tab.
            "task_id": f"extra_repeat_{i:04d}",
        })

        print(
            f"Task {i}: {query_id}, {poi_id}; "
            f"previous annotator: "
            f"{next(iter(votes[(query_id, poi_id)]))} "
            f"(assign a DIFFERENT person)"
        )

    payload = json.dumps(
        tasks, ensure_ascii=False
    ).replace("<", "\\u003c")

    html = Path(args.template).read_text(encoding="utf-8")
    if "__TASK_DATA__" not in html or "__DATA_KEY__" not in html:
        raise ValueError("Unsupported HTML template")

    html = html.replace("__TASK_DATA__", payload)
    html = html.replace(
        "__DATA_KEY__",
        hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16],
    )

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")

    print(
        f"Created {output}; complete with an "
        f"independent reviewer and export CSV."
    )


if __name__ == "__main__":
    main()
