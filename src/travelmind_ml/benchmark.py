import csv
import json
import math
from pathlib import Path
import time

import numpy as np
from .artifacts import sha256, write_json
from .data import load_profiles
from .metrics import ndcg_at_k, precision_at_k


def load_split(path, profiles):
    split = json.loads(Path(path).read_text())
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
    with open(path, newline="") as f:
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
        with open(adjudication, newline="") as f:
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


def benchmark_inputs(args):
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
    ranker = ContentContextRanker(
        SentenceTransformerEmbedder(meta["embedding_model"], meta["embedding_model_version"], True),
        args.config,
        args.taxonomy,
    )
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
    return {p: sha256(p) for p in paths}


def freeze(args):
    benchmark_inputs(args)
    target = Path(args.freeze_file)
    if target.exists():
        raise ValueError("Freeze already exists: use a new benchmark version")
    write_json(target, {"fingerprint": input_fingerprint(args), "status": "frozen_before_test"})


def claim_test(args):
    """Claim a hold-out once, atomically, before any test metrics are calculated."""
    from datetime import datetime, timezone

    frozen = json.loads(Path(args.freeze_file).read_text())
    fingerprint = input_fingerprint(args)
    if frozen["fingerprint"] != fingerprint:
        raise ValueError("Inputs changed after freeze")
    marker = Path(args.freeze_file).with_suffix(".test-access.json")
    try:
        with marker.open("x") as output:
            json.dump(
                {"accessed_at": datetime.now(timezone.utc).isoformat(), "fingerprint": fingerprint}, output
            )
    except FileExistsError as error:
        raise ValueError("Hold-out already used; existing report is the final measurement") from error
