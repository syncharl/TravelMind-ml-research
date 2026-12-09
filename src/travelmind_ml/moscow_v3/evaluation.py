import hashlib
import json
import math
import random

import numpy as np

from travelmind_ml.metrics import ndcg_at_k, precision_at_k
from .ranking import BASE, data, dump, read_json, read_rows, release_fingerprint, sha, write_rows

GRADE_FIELDS = [
    "task",
    "query",
    "place",
    "card",
    "address",
    "price_as_listed",
    "hours_as_listed",
    "listing_lastedit",
    "source",
    "guide_source",
    "wikidata_source",
    "website",
    "assessor",
    "grade",
    "note",
]


def stable(*parts):
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


def validate():
    manifest = read_json(BASE / "manifest.json")
    for p, digest in manifest["sha256"].items():
        if sha(BASE / p) != digest:
            raise ValueError(f"Snapshot changed: {p}")
    places, profiles = data()
    cfg = read_json(BASE / "protocol.json")
    runs = read_json(BASE / "data/rankings.json")
    study = {q["profile_id"] for q in read_rows(BASE / "data/study_tasks.csv")}
    if set(runs) != set(profiles) | study:
        raise ValueError("Rank/profile mismatch")
    if len(places) < cfg["top_k"] or any(set(row) != set(cfg["variants"]) for row in runs.values()):
        raise ValueError("Invalid benchmark or runs")
    raw_pois = read_rows(BASE / "data/places.csv")
    raw_profiles = read_rows(BASE / "data/profiles.csv")
    if len({p["poi_id"] for p in raw_pois}) != len(raw_pois) or len(profiles) != len(raw_profiles):
        raise ValueError("Duplicate entity or profile ID")
    family_splits = {}
    for q in profiles.values():
        if family_splits.setdefault(q["scenario_family"], q["split"]) != q["split"]:
            raise ValueError("Scenario family leaked across splits")
    traffic = {r["poi_id"]: r for r in read_rows(BASE / "data/pageviews.csv")}
    for pid, p in places.items():
        record = traffic[pid]
        if (
            len(p["article_intro"]) < 90
            or not p["article_url"]
            or int(p["views_month"]) != int(record["views_month"])
        ):
            raise ValueError(f"Incomplete card or traffic mismatch: {pid}")
        if record["source"] == "daily_sum" and sum(
            int(v) for day, v in record.items() if day[:4].isdigit()
        ) != int(p["views_month"]):
            raise ValueError(f"Daily traffic does not sum to monthly traffic: {pid}")
    popular = sorted(places, key=lambda pid: (-int(places[pid]["views_month"]), pid))[: cfg["top_k"]]
    if any(r["E0"] != popular for r in runs.values()):
        raise ValueError("E0 disagrees with measured pageviews")
    for row in runs.values():
        for ranked in row.values():
            if len(ranked) != cfg["top_k"] or len(set(ranked)) != len(ranked) or set(ranked) - places.keys():
                raise ValueError("Invalid top-10")
    return manifest


def pool_for(split, pois, profiles, runs, cfg):
    entries = []
    for q, r in sorted(profiles.items()):
        if r["split"] != split:
            continue
        union = {p for rank in runs[q].values() for p in rank}
        rng = random.Random(stable(cfg["seed"], q, "controls"))
        controls = rng.sample(
            sorted(pois.keys() - union), min(cfg["random_per_query"], len(pois) - len(union))
        )
        all_ids = sorted(union | set(controls), key=lambda p: stable(q, p, "repeat", cfg["seed"]))
        for i, p in enumerate(all_ids):
            entries.append(
                {
                    "task": stable(cfg["id"], q, p)[:18],
                    "q": q,
                    "p": p,
                    "repeat": i < math.ceil(len(all_ids) * cfg["repeat_fraction"]),
                }
            )
    if not entries or len(entries) != len({r["task"] for r in entries}):
        raise ValueError("Empty split or repeated key")
    return entries


def human_card(row, pois, profiles):
    poi = pois[row["p"]]
    return {
        "task": row["task"],
        "query": profiles[row["q"]]["query"],
        "place": poi["name"],
        "card": " ".join(filter(None, [poi["description"], poi["article_intro"], poi["guide_note"]])),
        "address": poi["address"],
        "price_as_listed": poi["price_as_listed"],
        "hours_as_listed": poi["hours_as_listed"],
        "listing_lastedit": poi["guide_lastedit"],
        "guide_source": poi["guide_url"],
        "wikidata_source": poi["wikidata_url"],
        "website": poi["website"],
        "source": poi["article_url"] or poi["wikidata_url"],
        "assessor": "",
        "grade": "",
        "note": "",
    }


def write_new(path, fields, rows):
    if path.exists():
        raise ValueError(f"File already exists; preserve filled sheets: {path}")
    write_rows(path, fields, rows, excel=True)


def packets(work, split):
    validate()
    pois, profiles = data()
    entries = pool_for(
        split, pois, profiles, read_json(BASE / "data/rankings.json"), read_json(BASE / "protocol.json")
    )
    out = work / split
    for role, rows in [("primary", entries), ("secondary", [r for r in entries if r["repeat"]])]:
        path = out / (role + ".csv")
        if not path.exists():
            ordered = sorted(rows, key=lambda x: stable(role, x["task"]))
            write_new(path, GRADE_FIELDS, (human_card(r, pois, profiles) for r in ordered))
    return {"split": split, "pairs": len(entries), "double": sum(r["repeat"] for r in entries)}


def grades(path, expected):
    rows = read_rows(path)
    if {r["task"] for r in rows} != expected or len(rows) != len(expected):
        raise ValueError(f"Unexpected/missing/duplicate task IDs in {path}")
    result = {}
    for r in rows:
        who = r["assessor"].strip().casefold()
        if not who or r["grade"].strip() not in ("0", "1", "2", "3"):
            raise ValueError(f"Enter assessor and grade 0..3: {path.name}, task {r['task']}")
        result[r["task"]] = (who, int(r["grade"].strip()))
    return result


def resolved(work, split, *, prepare=False):
    validate()
    pois, profiles = data()
    runs = read_json(BASE / "data/rankings.json")
    cfg = read_json(BASE / "protocol.json")
    entries = pool_for(split, pois, profiles, runs, cfg)
    ids = {r["task"] for r in entries}
    repeats = {r["task"] for r in entries if r["repeat"]}
    out = work / split
    first = grades(out / "primary.csv", ids)
    second = grades(out / "secondary.csv", repeats)
    if any(first[t][0] == second[t][0] for t in repeats):
        raise ValueError("Repeat rating needs another assessor")
    conflicts = {t for t in repeats if first[t][1] != second[t][1]}
    arb = out / "adjudication.csv"
    if prepare:
        if not arb.exists():
            write_new(
                arb,
                GRADE_FIELDS,
                (
                    human_card(r, pois, profiles)
                    for r in sorted(entries, key=lambda r: stable("arb", r["task"]))
                    if r["task"] in conflicts
                ),
            )
        else:
            old = read_rows(arb)
            if {r["task"] for r in old} != conflicts or len(old) != len(conflicts):
                raise ValueError("Conflict IDs changed after adjudication export")
        return {"conflicts": len(conflicts), "repeat": len(repeats)}
    third = grades(arb, conflicts) if conflicts else {}
    if any(third[t][0] in {first[t][0], second[t][0]} for t in conflicts):
        raise ValueError("A third independent assessor must resolve each disagreement")
    truth = {}
    for r in entries:
        t = r["task"]
        truth.setdefault(r["q"], {})[r["p"]] = third.get(t, first[t])[1]
    return truth, {
        "pairs": len(ids),
        "double": len(repeats),
        "disagreed": len(conflicts),
        "exact_agreement": (len(repeats) - len(conflicts)) / len(repeats),
    }


def div(rank, pois, k):
    return len({pois[p]["category"] for p in rank[:k]}) / k


def compare(pois, runs, truth, cfg, families=None):
    keys = sorted(truth)
    by_query = {}
    k = cfg["top_k"]
    for q in keys:
        by_query[q] = {
            m: [ndcg_at_k(ids, truth[q], k), precision_at_k(ids, truth[q], 5), div(ids, pois, k)]
            for m, ids in runs[q].items()
        }
    mat = {m: np.array([by_query[q][m] for q in keys]) for m in cfg["variants"]}
    summary = {
        m: dict(zip(["ndcg10", "p5", "category_share10"], arr.mean(axis=0).tolist(), strict=True))
        for m, arr in mat.items()
    }
    families = families or {q: q for q in keys}
    family_names = sorted({families[q] for q in keys})
    groups = np.array([family_names.index(families[q]) for q in keys])
    size = np.bincount(groups)
    draw = np.random.default_rng(cfg["seed"]).integers(len(size), size=(cfg["bootstrap_samples"], len(size)))
    denominators = size[draw].sum(axis=1)
    one_alpha = cfg["familywise_alpha"] / cfg["primary_endpoints"]

    def contrast(m, b, i, threshold):
        v = mat[m][:, i] - mat[b][:, i]
        sims = np.bincount(groups, weights=v)[draw].sum(axis=1) / denominators
        low, high = np.quantile(sims, [0.025, 0.975])
        lower = float(np.quantile(sims, one_alpha))
        return {
            "delta": float(v.mean()),
            "ci95": [float(low), float(high)],
            "simultaneous_lower": lower,
            "threshold": threshold,
            "point_meets": bool(v.mean() >= threshold),
            "lower_meets": lower >= threshold,
        }

    effects = {
        "H1": contrast("E2", "E0", 0, cfg["h1_min_ndcg"]),
        "H2": contrast("E2_QE", "E2", 0, cfg["h2_min_ndcg"]),
        "H3D_div": contrast("E2_MMR", "E2", 2, cfg["h3d_min_diversity"]),
        "H3D_quality": contrast("E2_MMR", "E2", 0, cfg["h3d_min_ndcg"]),
    }

    def decisions(key):
        return {
            "H1": effects["H1"][key],
            "H2": effects["H2"][key],
            "H3D": effects["H3D_div"][key] and effects["H3D_quality"][key],
        }

    return {
        "profiles": len(keys),
        "scenario_families": len(size),
        "zero_idcg": sum(not any(g.values()) for g in truth.values()),
        "summary": summary,
        "effects": effects,
        "point_thresholds_met": decisions("point_meets"),
        "lower_bounds_meet_thresholds": decisions("lower_meets"),
        "by_profile": by_query,
    }


def label_digest(work, split):
    return {
        f: sha(work / split / f)
        for f in ("primary.csv", "secondary.csv", "adjudication.csv")
        if (work / split / f).exists()
    }


def evaluate(work, split):
    fp = release_fingerprint()
    if split == "test":
        frozen = read_json(work / "freeze.json")
        if frozen != {
            "release": fp,
            "dev_report": sha(work / "dev_report.json"),
            "dev_labels": label_digest(work, "dev"),
        }:
            raise ValueError("Dev inputs differ from freeze")
    truth, annotation = resolved(work, split)
    identity = {"release": fp, "labels": label_digest(work, split)}
    if split == "test":
        # Immutable commitment precedes metrics. Identical inputs may recover an interrupted computation.
        guard = work / "test_inputs.json"
        body = json.dumps(identity, sort_keys=True)
        try:
            with guard.open("x", encoding="utf-8") as file:
                file.write(body)
        except FileExistsError:
            if read_json(guard) != identity:
                raise ValueError("This test was already opened with other inputs") from None
    pois, profiles = data()
    result = compare(
        pois,
        read_json(BASE / "data/rankings.json"),
        truth,
        read_json(BASE / "protocol.json"),
        {q: profiles[q]["scenario_family"] for q in truth},
    )
    result.update(split=split, annotation=annotation, **identity)
    dump(work / (split + "_report.json"), result)
    return {k: v for k, v in result.items() if k not in ("by_profile", "labels")}


def freeze(work):
    validate()
    report = read_json(work / "dev_report.json")
    fp = release_fingerprint()
    if report["release"] != fp or report["labels"] != label_digest(work, "dev") or report["split"] != "dev":
        raise ValueError("Re-evaluate current dev labels before freezing")
    obj = {"release": fp, "dev_report": sha(work / "dev_report.json"), "dev_labels": report["labels"]}
    path = work / "freeze.json"
    if path.exists() and read_json(path) != obj:
        raise ValueError("This release has already been frozen with other inputs")
    dump(path, obj)
    return obj


def pilot_report():
    validate()
    pois, profiles = data()
    runs = read_json(BASE / "data/rankings.json")
    rows = read_rows(BASE / "data/pilot_qrels.csv")
    truth = {}
    for r in rows:
        q, p = r["profile_id"], r["poi_id"]
        if profiles[q]["split"] != "pilot" or p in truth.get(q, {}) or r["grade"] not in ("0", "1", "2", "3"):
            raise ValueError("Invalid exploratory pilot qrel")
        truth.setdefault(q, {})[p] = int(r["grade"])
    if set(truth) != {q for q, r in profiles.items() if r["split"] == "pilot"}:
        raise ValueError("Incomplete pilot")
    expected = pool_for("pilot", pois, profiles, runs, read_json(BASE / "protocol.json"))
    if {(r["q"], r["p"]) for r in expected} != {
        (q, p) for q, grades_for_q in truth.items() for p in grades_for_q
    }:
        raise ValueError("Pilot qrels differ from the frozen candidate pool")
    result = compare(pois, runs, truth, read_json(BASE / "protocol.json"))
    result["scope"] = "Exploratory synthetic profiles and single AI assessor; no human confirmation"
    return result
