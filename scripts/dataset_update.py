"""Versioned POI dataset updates for TravelMind.

Commands:
  baseline: preserve an existing consistent dataset + embeddings + benchmark inputs.
  diff:     compare a proposed CSV with a preserved dataset.
  upgrade:  create a new independent dataset version, reusing safe embeddings
            while conservatively invalidating labels for all changed POIs.
  audit:    discover unjudged top-10 pairs and optionally make an offline form.

Run every command from the repository root, via `uv run python scripts/dataset_update.py ...`.
Existing dataset versions are never overwritten by baseline or upgrade.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import tempfile

import numpy as np

from travelmind_ml.artifacts import sha256, write_json
from travelmind_ml.data import load_pois, load_profiles
from travelmind_ml.embeddings import load_artifact
from travelmind_ml.text import poi_to_text

COLUMNS = ("query_id", "poi_id", "relevance", "annotator_id")
SNAPSHOT_FILES = {
    "profiles.csv": "profiles",
    "split.json": "split_file",
    "judgements.csv": "judgements",
    "adjudication.csv": "adjudication",
    "ranker.yaml": "config",
    "taxonomy.yaml": "taxonomy",
}


def csv_rows(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_rows(path, rows, columns=COLUMNS):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def stable_manifest(destination, version, metadata):
    tracked = [p for p in destination.rglob("*") if p.is_file() and p.name != "manifest.json"]
    hashes = {p.relative_to(destination).as_posix(): sha256(p) for p in sorted(tracked)}
    write_json(
        destination / "manifest.json",
        {
            "format": "travelmind-dataset-snapshot-v1",
            "version": version,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "files_sha256": hashes,
            **metadata,
        },
    )


def verify_snapshot(directory):
    directory = Path(directory)
    m = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if m.get("format") != "travelmind-dataset-snapshot-v1":
        raise ValueError("Unsupported or missing snapshot manifest")
    # Annotation CSVs may be appended during the active version's annotation phase.
    # The input snapshot for an *upgrade*, however, must be resealed first.
    stale = [
        name
        for name, digest in m["files_sha256"].items()
        if not (directory / name).is_file() or sha256(directory / name) != digest
    ]
    if stale:
        raise ValueError(
            "Snapshot files changed after manifest creation: "
            + ", ".join(stale)
            + "; seal again with 'seal' after reviewing the changes"
        )
    return m


def seal_snapshot(directory):
    directory = Path(directory)
    m = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if m.get("format") != "travelmind-dataset-snapshot-v1":
        raise ValueError("Not a TravelMind snapshot")
    # Check all associated source files and embeddings; the annotation phase may
    # legitimately have changed judgements/adjudication, but not dataset/model files.
    for name, digest in m["files_sha256"].items():
        if name in {"judgements.csv", "adjudication.csv"}:
            continue
        if sha256(directory / name) != digest:
            raise ValueError("Non-annotation artifact changed; create a new dataset version: " + name)
    load_artifact(directory / "pois.csv", directory / "embeddings")
    m["files_sha256"] = {
        p.relative_to(directory).as_posix(): sha256(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file() and p.name != "manifest.json"
    }
    m["sealed_at"] = datetime.now(timezone.utc).isoformat()
    write_json(directory / "manifest.json", m)
    print(f"Sealed snapshot: {directory}")


def write_new_dir(destination, producer):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite dataset version: {destination}")
    staging = Path(tempfile.mkdtemp(prefix=".dataset-stage-", dir=destination.parent))
    try:
        producer(staging)
        # Best-effort single-directory publish; no pre-existing version replaced.
        if destination.exists():
            raise FileExistsError(destination)
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def check_version(version):
    if (
        not version
        or not all(c.isascii() and (c.isalnum() or c in "-_.") for c in version)
        or version.startswith(".")
    ):
        raise ValueError("Version must contain only letters, digits, _, - or . and not start with '.'")


def diff_pois(old, new):
    old_by_id = {p.poi_id: p for p in old}
    new_by_id = {p.poi_id: p for p in new}
    left = {pid: p.model_dump(mode="json") for pid, p in old_by_id.items()}
    right = {pid: p.model_dump(mode="json") for pid, p in new_by_id.items()}
    added = sorted(right.keys() - left.keys())
    removed = sorted(left.keys() - right.keys())
    modified = []
    for pid in sorted(left.keys() & right.keys()):
        changes = sorted(k for k in left[pid] if left[pid][k] != right[pid][k])
        if changes:
            modified.append(
                {
                    "poi_id": pid,
                    "changed_fields": changes,
                    "embedding_text_changed": poi_to_text(old_by_id[pid]) != poi_to_text(new_by_id[pid]),
                }
            )
    return {
        "old_count": len(old),
        "new_count": len(new),
        "added": added,
        "removed": removed,
        "modified": modified,
        "unchanged_count": len(left.keys() & right.keys()) - len(modified),
        "policy": "All human annotations for modified or removed POIs are invalidated conservatively, even if only non-text fields changed.",
    }


def summarize(diff):
    return (
        f"POI: {diff['old_count']} -> {diff['new_count']} | "
        f"added {len(diff['added'])}, removed {len(diff['removed'])}, "
        f"modified {len(diff['modified'])}, unchanged {diff['unchanged_count']}"
    )


def command_baseline(a):
    check_version(a.version)
    # A baseline is only reliable when every vector matches the exact dataset.
    pois, _, meta = load_artifact(a.pois, a.embeddings)
    load_profiles(a.profiles)
    if not pois:
        raise ValueError("Empty catalog")
    dest = Path(a.root) / a.version

    def producer(staging):
        shutil.copy2(a.pois, staging / "pois.csv")
        shutil.copytree(a.embeddings, staging / "embeddings")
        for name, field in SNAPSHOT_FILES.items():
            source = Path(getattr(a, field))
            if not source.exists() and name == "adjudication.csv":
                save_rows(staging / name, [])
            else:
                shutil.copy2(source, staging / name)
        stable_manifest(
            staging,
            a.version,
            {
                "source": "baseline",
                "poi_count": len(pois),
                "embedding_model": meta["embedding_model"],
                "embedding_model_version": meta["embedding_model_version"],
                "poi_text_code_sha256": sha256("src/travelmind_ml/text.py"),
            },
        )
        load_artifact(staging / "pois.csv", staging / "embeddings")

    write_new_dir(dest, producer)
    print(f"Baseline saved: {dest}; {len(pois)} POIs. Source files untouched.")


def command_diff(a):
    verify_snapshot(a.baseline)
    before = load_pois(Path(a.baseline) / "pois.csv")
    after = load_pois(a.pois)
    diff = diff_pois(before, after)
    diff["baseline"] = str(a.baseline)
    diff["candidate_sha256"] = sha256(a.pois)
    write_json(a.report, diff)
    print(summarize(diff))
    print(f"Full report: {a.report}")


def filter_annotations(baseline, staging, diff):
    stale_ids = set(diff["removed"]) | {x["poi_id"] for x in diff["modified"]}
    reason = {pid: "removed" for pid in diff["removed"]}
    reason.update({x["poi_id"]: "modified" for x in diff["modified"]})
    invalid = []
    preserved = {}
    for name in ("judgements.csv", "adjudication.csv"):
        rows = csv_rows(baseline / name)
        keep = []
        for r in rows:
            if r["poi_id"] in stale_ids:
                invalid.append(
                    {
                        **{key: r.get(key, "") for key in COLUMNS},
                        "source": name,
                        "invalidation_reason": reason[r["poi_id"]],
                    }
                )
            else:
                keep.append(r)
        save_rows(staging / name, keep)
        preserved[name] = len(keep)
    save_rows(staging / "invalidated_annotations.csv", invalid, (*COLUMNS, "source", "invalidation_reason"))
    return {"preserved_annotations": preserved, "invalidated_annotation_rows": len(invalid)}


def command_upgrade(a):
    check_version(a.version)
    baseline = Path(a.baseline)
    verify_snapshot(baseline)
    baseline_info = json.loads((baseline / "manifest.json").read_text(encoding="utf-8"))
    if (
        baseline_info.get("poi_text_code_sha256")
        and baseline_info["poi_text_code_sha256"] != sha256("src/travelmind_ml/text.py")
        and not a.full_reembed
    ):
        raise ValueError("poi_to_text() implementation changed: run upgrade with --full-reembed")
    old, old_matrix, meta = load_artifact(baseline / "pois.csv", baseline / "embeddings")
    new = load_pois(a.pois)
    diff = diff_pois(old, new)
    dest = Path(a.root) / a.version
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite dataset version: {dest}")
    old_indices = {p.poi_id: i for i, p in enumerate(old)}
    need_encode = [
        (i, p)
        for i, p in enumerate(new)
        if a.full_reembed
        or p.poi_id not in old_indices
        or poi_to_text(p) != poi_to_text(old[old_indices[p.poi_id]])
    ]
    dim = int(meta["dimension"])
    matrix = np.empty((len(new), dim), dtype=np.float32)
    for i, poi in enumerate(new):
        if (
            not a.full_reembed
            and poi.poi_id in old_indices
            and poi_to_text(poi) == poi_to_text(old[old_indices[poi.poi_id]])
        ):
            matrix[i] = old_matrix[old_indices[poi.poi_id]]
    if need_encode:
        from travelmind_ml.embeddings import SentenceTransformerEmbedder

        model = SentenceTransformerEmbedder(
            meta["embedding_model"],
            revision=meta["embedding_model_version"],
            local_files_only=not a.allow_download,
        )
        if model.dimension != dim or model.revision != meta["embedding_model_version"]:
            raise ValueError("Embedding model version or dimension changed")
        fresh = model.encode_documents([poi_to_text(p) for _, p in need_encode])
        if fresh.shape != (len(need_encode), dim) or not np.isfinite(fresh).all():
            raise ValueError("Embedding output invalid")
        for (i, _), row in zip(need_encode, fresh, strict=True):
            matrix[i] = row
    if not np.isfinite(matrix).all() or not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-4):
        raise ValueError("Invalid resulting embeddings")

    def producer(staging):
        shutil.copy2(a.pois, staging / "pois.csv")
        for name in ("profiles.csv", "split.json", "ranker.yaml", "taxonomy.yaml"):
            shutil.copy2(baseline / name, staging / name)
        annotation_stats = filter_annotations(baseline, staging, diff)
        write_json(staging / "dataset_diff.json", diff)
        embeds = staging / "embeddings"
        embeds.mkdir()
        np.save(embeds / "embeddings.npy", matrix, allow_pickle=False)
        write_json(embeds / "poi_ids.json", [p.poi_id for p in new])
        updated_meta = dict(meta)
        updated_meta.update(
            {
                "dataset_sha256": sha256(staging / "pois.csv"),
                "count": len(new),
                "dimension": dim,
                "embeddings_sha256": sha256(embeds / "embeddings.npy"),
                "poi_ids_sha256": sha256(embeds / "poi_ids.json"),
                "reused_vectors": len(new) - len(need_encode),
                "recomputed_vectors": len(need_encode),
            }
        )
        write_json(embeds / "manifest.json", updated_meta)
        load_artifact(staging / "pois.csv", embeds)
        stable_manifest(
            staging,
            a.version,
            {
                "source": "upgrade",
                "baseline": str(baseline),
                "poi_count": len(new),
                "embedding_model": meta["embedding_model"],
                "embedding_model_version": meta["embedding_model_version"],
                "reused_vectors": len(new) - len(need_encode),
                "recomputed_vectors": len(need_encode),
                "poi_text_code_sha256": sha256("src/travelmind_ml/text.py"),
                **annotation_stats,
            },
        )

    write_new_dir(dest, producer)
    print(summarize(diff))
    print(f"New version: {dest}; reused vectors {len(new) - len(need_encode)}, recomputed {len(need_encode)}")
    print(
        "Annotations for ALL modified/removed POIs were moved to invalidated_annotations.csv; never assigned automatic relevance=0."
    )
    print("Run 'audit --dataset ... --split all --html ...' before benchmarking.")


def command_audit(a):
    # During active annotation the manifest is stale until seal, so verify
    # only core immutable artifacts; allow judgements/adjudication to evolve.
    ds = Path(a.dataset)
    m = json.loads((ds / "manifest.json").read_text(encoding="utf-8"))
    for name, value in m["files_sha256"].items():
        if name in {"judgements.csv", "adjudication.csv"}:
            continue
        if sha256(ds / name) != value:
            raise ValueError("Changed fixed snapshot file: " + name)
    from travelmind_ml.benchmark import load_judgements, load_split
    from travelmind_ml.embeddings import SentenceTransformerEmbedder
    from travelmind_ml.ranker import ContentContextRanker

    pois, matrix, meta = load_artifact(ds / "pois.csv", ds / "embeddings")
    profiles = load_profiles(ds / "profiles.csv")
    split = load_split(ds / "split.json", profiles)
    labels, pairs = load_judgements(
        ds / "judgements.csv", profiles, {p.poi_id for p in pois}, ds / "adjudication.csv"
    )
    config_path = a.config or str(ds / "ranker.yaml")
    ranker = ContentContextRanker(
        SentenceTransformerEmbedder(meta["embedding_model"], meta["embedding_model_version"], True),
        config_path,
        str(ds / "taxonomy.yaml"),
    )
    selected_ids = sorted(profiles) if a.split == "all" else split[a.split]
    missing = set()
    for query_id in selected_ids:
        profile = profiles[query_id]
        for variant in ("E0", "E1", "E2", "E3"):
            for result in ranker.recommend(profile, pois, 10, matrix, variant):
                if result.poi_id not in labels[query_id]:
                    missing.add((query_id, result.poi_id))
    tasks = sorted(missing)
    report = {
        "dataset_version": m["version"],
        "split": a.split,
        "ranker_config": config_path,
        "ranker_config_sha256": sha256(config_path),
        "profiles_checked": len(selected_ids),
        "unique_judged_pairs": len(pairs),
        "unjudged_top10_pairs": len(tasks),
        "missing_pairs": [{"query_id": q, "poi_id": p} for q, p in tasks],
    }
    write_json(a.out, report)
    print(f"Coverage: {len(tasks)} missing top-10 pairs across {len(selected_ids)} profiles; report {a.out}")
    if a.html and tasks:
        lookup = {p.poi_id: p for p in pois}
        randomizer = random.Random(42)
        randomizer.shuffle(tasks)
        # Preserve a 20% double-labelled rate over the enlarged pool.
        existing_double = sum(len(votes) >= 2 for votes in pairs.values())
        required_double = math.ceil(0.2 * (len(pairs) + len(tasks)))
        needed_double = min(len(tasks), max(0, required_double - existing_double))
        if existing_double + needed_double < required_double:
            print("WARNING: Additional double labels needed among previously single-labelled pairs")
        repeat = set(randomizer.sample(range(len(tasks)), needed_double))
        records = [
            {
                "query_id": q,
                "poi_id": pid,
                "profile": profiles[q].model_dump(mode="json"),
                "poi": lookup[pid].model_dump(mode="json"),
                "task_id": str(i),
                "assignment": "primary",
            }
            for i, (q, pid) in enumerate(tasks)
        ]
        records += [{**records[i], "task_id": f"{i}b", "assignment": "secondary"} for i in sorted(repeat)]
        blob = json.dumps(records, ensure_ascii=False).replace("<", "\\u003c")
        page = Path(a.template).read_text(encoding="utf-8")
        if "__TASK_DATA__" not in page or "__DATA_KEY__" not in page:
            raise ValueError("Not a supported annotation HTML template")
        page = page.replace("__TASK_DATA__", blob).replace(
            "__DATA_KEY__", hashlib.sha256(blob.encode()).hexdigest()[:16]
        )
        out = Path(a.html)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(page, encoding="utf-8")
        print(f"Annotation form: {out} ({len(tasks)} primary + {needed_double} secondary tasks)")
    elif a.html:
        print("Coverage complete: no additional annotation form needed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    baseline = sub.add_parser(
        "baseline", help="Copy consistent live inputs into an independent dataset version"
    )
    baseline.add_argument("--version", required=True)
    baseline.add_argument("--root", default="data/benchmarks")
    baseline.add_argument("--pois", default="data/final/pois.csv")
    baseline.add_argument("--embeddings", default="data/embeddings")
    baseline.add_argument("--profiles", default="data/benchmark/profiles.csv")
    baseline.add_argument("--split-file", default="data/benchmark/split.json")
    baseline.add_argument("--judgements", default="data/benchmark/judgements.csv")
    baseline.add_argument("--adjudication", default="data/benchmark/adjudication.csv")
    baseline.add_argument("--config", default="configs/ranker.yaml")
    baseline.add_argument("--taxonomy", default="configs/taxonomy.yaml")
    baseline.set_defaults(func=command_baseline)
    diff = sub.add_parser("diff", help="Report changes without modifying files")
    diff.add_argument("--baseline", required=True)
    diff.add_argument("--pois", default="data/final/pois.csv")
    diff.add_argument("--report", default="reports/dataset_update_diff.json")
    diff.set_defaults(func=command_diff)
    upgrade = sub.add_parser("upgrade", help="Create a new version from prior dataset and changed CSV")
    upgrade.add_argument("--baseline", required=True)
    upgrade.add_argument("--version", required=True)
    upgrade.add_argument("--root", default="data/benchmarks")
    upgrade.add_argument("--pois", default="data/final/pois.csv")
    upgrade.add_argument("--full-reembed", action="store_true")
    upgrade.add_argument(
        "--allow-download", action="store_true", help="Download E5 weights if not already cached"
    )
    upgrade.set_defaults(func=command_upgrade)
    audit = sub.add_parser(
        "audit", help="Find missing top-10 relevance judgements and create an offline form"
    )
    audit.add_argument("--dataset", required=True)
    audit.add_argument("--split", choices=["dev", "test", "all"], default="all")
    audit.add_argument("--out", default="reports/coverage.json")
    audit.add_argument("--config", help="Override ranker weights for this coverage audit")
    audit.add_argument("--html", help="Offline HTML form output path")
    audit.add_argument("--template", default="docs/research/annotation-template.html")
    audit.set_defaults(func=command_audit)
    seal = sub.add_parser("seal", help="Recalculate annotation checksums after reviewed annotation changes")
    seal.add_argument("--dataset", required=True)
    seal.set_defaults(func=lambda a: seal_snapshot(a.dataset))
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
