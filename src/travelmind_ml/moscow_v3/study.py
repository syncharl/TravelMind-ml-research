"""Counterbalanced, paired map-search study with participant-level analysis."""

from collections import Counter
import html
import json
import random

import numpy as np

from .ranking import BASE, data, dump, read_json, read_rows, release_fingerprint, sha, write_rows

SEQUENCES = (
    ("a", "manual", "b", "assisted"),
    ("a", "assisted", "b", "manual"),
    ("b", "manual", "a", "assisted"),
    ("b", "assisted", "a", "manual"),
)


def allocation(cfg):
    n = cfg["study_participants"]
    if n % 4:
        raise ValueError("Study size must balance four sequences")
    assignments = list(SEQUENCES) * (n // 4)
    random.Random(cfg["seed"]).shuffle(assignments)
    return [
        {"participant": f"P{i:03}", "period": p, "brief": "study-" + task, "arm": arm}
        for i, (a, x, b, y) in enumerate(assignments, 1)
        for p, (task, arm) in enumerate(((a, x), (b, y)), 1)
    ]


def prepare(work):
    from .evaluation import validate

    validate()
    cfg = read_json(BASE / "protocol.json")
    root = work / "userstudy"
    root.mkdir(exist_ok=True, parents=True)
    (root / "events").mkdir(exist_ok=True)
    pois, _ = data()
    tasks = {r["profile_id"]: r["query"] for r in read_rows(BASE / "data/study_tasks.csv")}
    ranks = read_json(BASE / "data/rankings.json")
    rows = allocation(cfg)
    write_rows(root / "allocation.csv", list(rows[0]), rows, excel=True)
    template = (BASE / "study_form.html").read_text(encoding="utf-8")
    for row in rows:
        key = row["brief"]
        cards = ""
        if row["arm"] == "assisted":
            for p in ranks[key]["E2"]:
                obj = pois[p]
                cards += f"<li><b>{html.escape(obj['name'])}</b> — {html.escape(obj['article_intro'][:320])} <a rel='noreferrer' target='_blank' href='{html.escape(obj['article_url'], quote=True)}'>Карточка</a></li>"
        payload = {**row, "release": release_fingerprint(), "limit": cfg["study_seconds"]}
        pa = json.dumps(payload, ensure_ascii=True).replace("<", "\\u003c")
        doc = (
            template.replace("__META__", pa)
            .replace("__QUERY__", html.escape(tasks[key]))
            .replace("__LIST__", ("<h2>Подборка TravelMind</h2><ol>" + cards + "</ol>") if cards else "")
        )
        (root / f"{row['participant']}-{row['period']}.html").write_text(doc, encoding="utf-8")
    return {"participants": len(rows) // 2, "session_files": len(rows), "folder": str(root)}


def summarize(work):
    from .evaluation import validate

    validate()
    root = work / "userstudy"
    cfg = read_json(BASE / "protocol.json")
    schedule = {(r["participant"], r["period"]): r for r in allocation(cfg)}
    releases = (release_fingerprint(), sha(BASE / "manifest.json"))
    seen = {}
    for path in sorted((root / "events").glob("*.json")):
        row = read_json(path)
        key = (row["participant"], row["period"])
        if (
            key in seen
            or key not in schedule
            or row.get("release") not in releases
            or any(schedule[key][f] != row[f] for f in ("arm", "brief"))
        ):
            raise ValueError(f"Unexpected or duplicate session: {path.name}")
        elapsed = row["elapsed_seconds"]
        if (
            not isinstance(elapsed, (int, float))
            or not np.isfinite(elapsed)
            or not 0 < elapsed <= cfg["study_seconds"]
        ):
            raise ValueError(f"Invalid timer: {path.name}")
        names = row["places"]
        if row["status"] == "accepted":
            if len(names) != 3 or len({v.strip().casefold() for v in names if v.strip()}) != 3:
                raise ValueError(f"Need three distinct accepted places: {path.name}")
        elif row["status"] != "timeout" or elapsed != cfg["study_seconds"]:
            raise ValueError(f"Invalid endpoint: {path.name}")
        seen[key] = row
    subjects = sorted({p for p, i in seen if (p, 1) in seen and (p, 2) in seen})
    counts = Counter((r["arm"], r["status"]) for r in seen.values())
    result = {
        "registered_sessions": len(seen),
        "expected_sessions": len(schedule),
        "complete_pairs": len(subjects),
        "sessions": {
            arm: {s: counts[arm, s] for s in ("accepted", "timeout")} for arm in ("manual", "assisted")
        },
        "median_seconds": {},
        "time_reduction": None,
        "lower_95": None,
        "threshold": cfg["time_min_reduction"],
        "status": "awaiting_sessions",
        "missing": [f"{p}-{i}" for p, i in schedule if (p, i) not in seen],
    }
    if subjects:
        observations = []
        for p in subjects:
            vals = {
                seen[p, i]["arm"]: (
                    seen[p, i]["elapsed_seconds"] if seen[p, i]["status"] == "accepted" else float("inf")
                )
                for i in (1, 2)
            }
            observations.append([vals["manual"], vals["assisted"]])
        arr = np.array(observations)
        med = np.median(arr, axis=0)
        result["median_seconds"] = {
            arm: float(v) if np.isfinite(v) else None
            for arm, v in zip(("manual", "assisted"), med, strict=True)
        }
        if np.all(np.isfinite(med)):
            result["time_reduction"] = float(1 - med[1] / med[0])
        if len(seen) == len(schedule):
            result["status"] = "median_unidentified_due_to_censoring"
            if result["time_reduction"] is not None:
                idx = np.random.default_rng(cfg["seed"]).integers(
                    len(arr), size=(cfg["bootstrap_samples"], len(arr))
                )
                meds = np.median(arr[idx], axis=1)
                ok = np.all(np.isfinite(meds), axis=1)
                effects = np.full(len(meds), -np.inf)
                effects[ok] = 1 - meds[ok, 1] / meds[ok, 0]
                lower = float(np.quantile(effects, 0.05, method="inverted_cdf"))
                result.update(
                    lower_95=lower if np.isfinite(lower) else None,
                    bootstrap_estimable_fraction=float(ok.mean()),
                    point_meets=result["time_reduction"] >= cfg["time_min_reduction"],
                    status="supported_in_pilot" if lower >= cfg["time_min_reduction"] else "not_established",
                )
    dump(root / "report.json", result)
    return result
