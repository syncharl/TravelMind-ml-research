import csv
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from .artifacts import sha256, write_json
from .data import load_profiles
from .metrics import ndcg_at_k, precision_at_k


# An engineering threshold, not a claim of statistical significance. Freeze this
# policy and a dev-only choice before opening an independent hold-out.
SELECTION_POLICY = {
    "version": "dev-simplicity-v2",
    "metric": "NDCG@10",
    "min_gain": 0.03,
    "complexity_order": ["E0", "E1", "E2", "E3"],
    "boundary": "strictly_less_than_min_gain_prefers_simpler",
}


def select_model(summary, policy=None):
    """Choose the simplest model less than min_gain below the best dev score.

    Exactly min_gain warrants the more complex model; ties prefer simplicity.
    Thus E3 needs at least min_gain over every simpler baseline, including E2.
    """
    policy = SELECTION_POLICY if policy is None else policy
    if policy != SELECTION_POLICY:
        raise ValueError("Unsupported selection policy")
    order, metric = policy["complexity_order"], policy["metric"]
    values = {variant: float(summary[variant][metric]) for variant in order}
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in values.values()):
        raise ValueError("Invalid selection metrics")
    best = max(values.values())
    return next(v for v in order if best - values[v] < policy["min_gain"] - 1e-12)


def confirm_selection(summary, frozen):
    """Confirm/reject the frozen dev choice without selecting a test winner."""
    if "selection" not in frozen:
        return {"status": "unavailable_legacy_freeze", "selected_on": None}
    selection = frozen["selection"]
    chosen, policy = selection["selected_model"], selection["policy"]
    return {
        "status": "confirmed" if select_model(summary, policy) == chosen else "rejected",
        "selected_model": chosen,
        "selected_on": "dev",
        "gain_vs_baselines": {
            variant: summary[chosen][policy["metric"]] - metrics[policy["metric"]]
            for variant, metrics in summary.items()
            if variant != chosen
        },
    }


def load_split(path, profiles):
    split = json.loads(Path(path).read_text(encoding="utf-8"))
    dev, test = split["dev"], split["test"]
    if (
        len(dev) != len(set(dev))
        or len(test) != len(set(test))
        or set(dev) & set(test)
        or set(dev + test) != set(profiles)
    ):
        raise ValueError("Invalid query-level split")
    return split


def load_judgements(path, profiles, poi_ids, adjudication=None):
    from collections import defaultdict

    pairs = defaultdict(dict)
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["query_id"] not in profiles or r["poi_id"] not in poi_ids:
                raise ValueError("Unknown profile/POI")
            if not r.get("annotator_id", "").startswith("ann_"):
                raise ValueError("Use anonymous ann_ annotator ID")
            value = int(r["relevance"])
            if value not in range(4):
                raise ValueError("Invalid relevance")
            key = (r["query_id"], r["poi_id"])
            ann = r["annotator_id"]
            if ann in pairs[key] and pairs[key][ann] != value:
                raise ValueError("Conflicting repeated annotation")
            pairs[key][ann] = value
    resolved = {}
    if adjudication and Path(adjudication).exists():
        with open(adjudication, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                v = int(r["relevance"])
                if v not in range(4) or not r.get("annotator_id", "").startswith("ann_"):
                    raise ValueError("Invalid adjudication")
                resolved[(r["query_id"], r["poi_id"])] = v
    labels = {q: {} for q in profiles}
    conflicts = []
    for key, votes in pairs.items():
        if len(set(votes.values())) > 1 and key not in resolved:
            conflicts.append(key)
            continue
        labels[key[0]][key[1]] = resolved.get(key, next(iter(votes.values())))
    if conflicts:
        raise ValueError(f"{len(conflicts)} pairs require human adjudication; see annotation import report")
    return labels, pairs


def evaluate(ranker, pois, embeddings, profiles, labels, variants=("E0", "E1", "E2", "E3")):
    rows = []
    missing_pairs = set()
    lookup = {p.poi_id: p for p in pois}
    for q, profile in profiles.items():
        for variant in variants:
            start = time.perf_counter()
            ranked = [r.poi_id for r in ranker.recommend(profile, pois, 10, embeddings, variant)]
            elapsed = (time.perf_counter() - start) * 1000
            truth = {pid: grade for pid, grade in labels[q].items() if ranker.eligible(profile, lookup[pid])}
            missing = set(ranked[:10]) - set(truth)
            if missing:
                missing_pairs.update((q, pid) for pid in missing)
                continue
            rows.append(
                {
                    "query_id": q,
                    "experiment": variant,
                    "Precision@5": precision_at_k(ranked, truth, 5),
                    "NDCG@10": ndcg_at_k(ranked, truth, 10),
                    "latency_ms": elapsed,
                    "ranked_poi_ids": ranked,
                }
            )
    if missing_pairs:
        write_json(
            "reports/additional_annotation_needed.json",
            [{"query_id": q, "poi_id": pid} for q, pid in sorted(missing_pairs)],
        )
        raise ValueError("Unjudged top-K: see reports/additional_annotation_needed.json")
    summary = {
        v: {
            "Precision@5": float(np.mean([r["Precision@5"] for r in rows if r["experiment"] == v])),
            "NDCG@10": float(np.mean([r["NDCG@10"] for r in rows if r["experiment"] == v])),
            "latency_p50_ms": float(
                np.percentile([r["latency_ms"] for r in rows if r["experiment"] == v], 50)
            ),
            "latency_p95_ms": float(
                np.percentile([r["latency_ms"] for r in rows if r["experiment"] == v], 95)
            ),
        }
        for v in variants
    }
    return rows, summary


def benchmark_inputs(args, *, load_model=True):
    from .embeddings import load_artifact, SentenceTransformerEmbedder
    from .ranker import ContentContextRanker

    pois, matrix, meta = load_artifact(args.pois, args.embeddings)
    if meta["embedding_model"] == "test-only":
        raise ValueError("Official benchmark requires real E5 embeddings")
    profiles = load_profiles(args.profiles)
    split = load_split(args.split_file, profiles)
    labels, pairs = load_judgements(args.judgements, profiles, {p.poi_id for p in pois}, args.adjudication)
    if len(profiles) < 40 or len(pairs) < 1000 or any(not labels[q] for q in profiles):
        raise ValueError("Human benchmark incomplete: requires >=40 profiles and >=1000 unique judged pairs")
    if sum(len(votes) >= 2 for votes in pairs.values()) < math.ceil(len(pairs) * 0.2):
        raise ValueError("At least 20% of pairs require two independent human annotators")
    embedder = (
        SentenceTransformerEmbedder(meta["embedding_model"], meta["embedding_model_version"], True)
        if load_model
        else None
    )
    ranker = ContentContextRanker(embedder, args.config, args.taxonomy)
    return pois, matrix, meta, profiles, split, labels, ranker


def add_arguments(p):
    for flag, default in {
        "pois": "data/final/pois.csv",
        "embeddings": "data/embeddings",
        "profiles": "data/benchmark/profiles.csv",
        "judgements": "data/benchmark/judgements.csv",
        "split-file": "data/benchmark/split.json",
        "adjudication": "data/benchmark/adjudication.csv",
        "config": "configs/ranker.yaml",
    }.items():
        p.add_argument("--" + flag, default=default)
    p.add_argument("--taxonomy", default="configs/taxonomy.yaml")


def input_fingerprint(args):
    paths = [
        args.pois,
        args.profiles,
        args.judgements,
        args.split_file,
        args.config,
        str(Path(args.embeddings) / "manifest.json"),
        args.taxonomy,
    ]
    if Path(args.adjudication).exists():
        paths.append(args.adjudication)
    # Relative POSIX paths make a moved checkout or an OS change hash-identical.
    return {Path(os.path.relpath(Path(p).resolve(), Path.cwd())).as_posix(): sha256(p) for p in paths}


def normalize_fingerprint(fingerprint):
    """Read legacy relative Windows keys; never rewrite a freeze/access marker."""
    normalized = {}
    for path, digest in fingerprint.items():
        key = path.replace("\\", "/")
        while key.startswith("./"):
            key = key[2:]
        if key in normalized:
            raise ValueError("Duplicate normalized fingerprint path")
        normalized[key] = digest
    return normalized


def validate_dev_report(report, fingerprint, pois, profiles, split, labels, ranker):
    """Check provenance, complete query/variant coverage and metrics from ranks."""
    if report.get("split") != "dev":
        raise ValueError("Freeze requires a dev report, never a test report")
    if normalize_fingerprint(report.get("fingerprint", {})) != normalize_fingerprint(fingerprint):
        raise ValueError("Dev report inputs changed; regenerate dev before freeze")
    order = SELECTION_POLICY["complexity_order"]
    expected = {(query, variant) for query in split["dev"] for variant in order}
    rows = report.get("per_query", [])
    actual = [(row.get("query_id"), row.get("experiment")) for row in rows]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Dev report requires complete, unique dev query/variant coverage")
    lookup = {poi.poi_id: poi for poi in pois}
    for row in rows:
        query = row["query_id"]
        profile = profiles[query]
        ranked = row.get("ranked_poi_ids", [])
        eligible = {pid for pid, poi in lookup.items() if ranker.eligible(profile, poi)}
        if (
            len(ranked) != min(10, len(eligible))
            or len(set(ranked)) != len(ranked)
            or not set(ranked) <= eligible
            or not set(ranked) <= labels[query].keys()
        ):
            raise ValueError("Dev report lacks complete, eligible, judged top-K rankings")
        truth = {pid: grade for pid, grade in labels[query].items() if pid in eligible}
        computed = {"Precision@5": precision_at_k(ranked, truth, 5), "NDCG@10": ndcg_at_k(ranked, truth, 10)}
        for metric, value in computed.items():
            if not math.isclose(row.get(metric, float("nan")), value, rel_tol=0, abs_tol=1e-12):
                raise ValueError("Dev report metrics do not match judged rankings")
    for variant in order:
        for metric in ("Precision@5", "NDCG@10"):
            mean = float(np.mean([row[metric] for row in rows if row["experiment"] == variant]))
            reported = report.get("summary", {}).get(variant, {}).get(metric, float("nan"))
            if not math.isclose(mean, reported, rel_tol=0, abs_tol=1e-12):
                raise ValueError("Dev report summary does not match per-query metrics")
    return select_model(report["summary"])


def freeze(args):
    target = Path(args.freeze_file)
    if target.exists():
        raise ValueError("Freeze already exists: use a new benchmark version")
    if not getattr(args, "dev_report", None):
        raise ValueError("Freeze requires --dev-report from the same inputs")
    pois, _, _, profiles, split, labels, ranker = benchmark_inputs(args, load_model=False)
    fingerprint = input_fingerprint(args)
    report = json.loads(Path(args.dev_report).read_text(encoding="utf-8"))
    selected = validate_dev_report(report, fingerprint, pois, profiles, split, labels, ranker)
    write_json(
        target,
        {
            "schema_version": 2,
            "fingerprint": fingerprint,
            "status": "frozen_before_test",
            "selection": {
                "selected_on": "dev",
                "selected_model": selected,
                "policy": SELECTION_POLICY,
                "dev_report_sha256": sha256(args.dev_report),
                "dev_experiment_id": report.get("experiment_id"),
                "dev_summary": report["summary"],
            },
        },
    )


def claim_test(args):
    """Claim a hold-out once, atomically, before any test metrics are calculated."""
    from datetime import datetime, timezone

    frozen = json.loads(Path(args.freeze_file).read_text(encoding="utf-8"))
    fingerprint = input_fingerprint(args)
    if normalize_fingerprint(frozen["fingerprint"]) != normalize_fingerprint(fingerprint):
        raise ValueError("Inputs changed after freeze")
    if frozen.get("schema_version") == 2:
        selection = frozen.get("selection", {})
        if (
            selection.get("selected_on") != "dev"
            or selection.get("policy") != SELECTION_POLICY
            or selection.get("selected_model") != select_model(selection.get("dev_summary", {}))
        ):
            raise ValueError("Invalid frozen dev selection")
    marker = Path(args.freeze_file).with_suffix(".test-access.json")
    try:
        with marker.open("x", encoding="utf-8") as output:
            json.dump(
                {"accessed_at": datetime.now(timezone.utc).isoformat(), "fingerprint": fingerprint}, output
            )
    except FileExistsError as error:
        raise ValueError("Hold-out already used; existing report is the final measurement") from error
    return frozen
