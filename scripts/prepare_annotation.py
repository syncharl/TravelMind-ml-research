import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
from travelmind_ml.artifacts import write_json
from travelmind_ml.data import load_profiles
from travelmind_ml.embeddings import load_artifact, SentenceTransformerEmbedder
from travelmind_ml.ranker import ContentContextRanker


def create_profiles(directory):
    directory.mkdir(parents=True, exist_ok=True)
    themes = [
        (["музеи", "история"], "Интересуют история города и музейные коллекции."),
        (["современное искусство", "галереи"], "Хочу познакомиться с современным искусством."),
        (["парки", "прогулки"], "Планирую прогулку на природе."),
        (["архитектура", "история"], "Хочу увидеть архитектуру разных эпох."),
        (["смотровые площадки", "виды"], "Ищу панорамные виды для фотографий."),
        (["театр", "искусство"], "Интересуют театр и культурные места."),
        (
            ["рынки", "достопримечательности"],
            "Хочу познакомиться с городскими рынками и достопримечательностями.",
        ),
        (["музеи", "парки"], "Хочу чередовать музеи и прогулки."),
    ]
    variants = [
        ("relaxed", 0, [], "Предпочитаю спокойный день."),
        ("balanced", 1, ["театр"], "Без театральных мероприятий."),
        ("active", 2, [], "Готов активно исследовать город."),
        ("relaxed", 3, ["рынки"], "Не хочу посещать рынки."),
        ("balanced", 4, [], "Бюджет гибкий, важнее интересные места."),
    ]
    rows = []
    for interests, text in themes:
        for pace, budget, avoid, extra in variants:
            rows.append(
                dict(
                    query_id=f"q{len(rows) + 1:03}",
                    city="Москва",
                    interests=json.dumps(interests, ensure_ascii=False),
                    avoid_tags=json.dumps(avoid, ensure_ascii=False),
                    budget_level=budget,
                    pace=pace,
                    free_text=text + " " + extra,
                )
            )
    with (directory / "profiles.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    ids = [r["query_id"] for r in rows]
    random.Random(42).shuffle(ids)
    write_json(directory / "split.json", {"seed": 42, "dev": sorted(ids[:28]), "test": sorted(ids[28:])})
    path = directory / "judgements.csv"
    if not path.exists():
        path.write_text("query_id,poi_id,relevance,annotator_id\n", encoding="utf-8", newline="\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--profiles-only", action="store_true")
    a = p.parse_args()
    directory = Path("data/benchmark")
    if not (directory / "profiles.csv").exists():
        create_profiles(directory)
    if a.profiles_only:
        return
    profiles = load_profiles(directory / "profiles.csv")
    pois, matrix, meta = load_artifact("data/final/pois.csv", "data/embeddings")
    if meta["embedding_model"] == "test-only":
        raise ValueError("Real annotation pool requires real E5 model")
    ranker = ContentContextRanker(
        SentenceTransformerEmbedder(meta["embedding_model"], meta["embedding_model_version"], True)
    )
    rng = random.Random(42)
    records = []
    lookup = {p.poi_id: p for p in pois}
    for q, profile in profiles.items():
        pool = {
            r.poi_id for v in ["E0", "E1", "E2", "E3"] for r in ranker.recommend(profile, pois, 10, matrix, v)
        }
        remaining = sorted(p.poi_id for p in pois if ranker.eligible(profile, p) and p.poi_id not in pool)
        rng.shuffle(remaining)
        pool.update(remaining[: max(0, 25 - len(pool))])
        ids = sorted(pool)
        rng.shuffle(ids)
        for pid in ids:
            poi = lookup[pid]
            records.append(
                {"query_id": q, "poi_id": pid, "profile": profile.model_dump(), "poi": poi.model_dump()}
            )
    rng.shuffle(records)
    repeat = set(rng.sample(range(len(records)), math.ceil(len(records) * 0.2)))
    tasks = [dict(r, task_id=str(i), assignment="primary") for i, r in enumerate(records)]
    tasks += [dict(records[i], task_id=str(i) + "b", assignment="secondary") for i in sorted(repeat)]
    output = Path("data/annotation")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "tasks.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["query_id", "poi_id", "assignment", "relevance", "annotator_id"],
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows({k: t.get(k, "") for k in w.fieldnames} for t in tasks)
    data = json.dumps(tasks, ensure_ascii=False).replace("<", "\\u003c")
    template = Path("docs/research/annotation-template.html").read_text(encoding="utf-8")
    fingerprint = hashlib.sha256(data.encode()).hexdigest()[:16]
    (output / "annotation.html").write_text(
        template.replace("__TASK_DATA__", data).replace("__DATA_KEY__", fingerprint), encoding="utf-8"
    )
    write_json(
        output / "manifest.json",
        {
            "unique_pairs": len(records),
            "tasks": len(tasks),
            "double_label_pairs": len(repeat),
            "dataset": meta,
            "fingerprint": fingerprint,
        },
    )
    write_json(
        "reports/annotation_manifest.json",
        {
            "unique_pairs": len(records),
            "tasks": len(tasks),
            "double_label_pairs": len(repeat),
            "dataset_sha256": meta["dataset_sha256"],
            "status": "awaiting_human_labels",
        },
    )
    print(f"{len(records)} unique pairs, {len(tasks)} tasks → {output}")


if __name__ == "__main__":
    main()
