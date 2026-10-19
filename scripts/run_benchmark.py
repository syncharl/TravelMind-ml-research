import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid
from travelmind_ml.benchmark import (
    add_arguments,
    benchmark_inputs,
    evaluate,
    freeze,
    input_fingerprint,
    claim_test,
)
from travelmind_ml.artifacts import write_json

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    add_arguments(p)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--freeze-file", default="reports/benchmark_freeze.json")
    p.add_argument("--out", default="reports/experiments")
    a = p.parse_args()
    if a.freeze:
        freeze(a)
        raise SystemExit("Frozen before test")
    pois, matrix, meta, profiles, split, labels, ranker = benchmark_inputs(a)
    selected = {q: profiles[q] for q in split[a.split]}
    if a.split == "test":
        claim_test(a)
    rows, summary = evaluate(ranker, pois, matrix, selected, labels)
    run_id = "exp_" + uuid.uuid4().hex[:12]
    result = {
        "experiment_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "split": a.split,
        "versions": meta,
        "ranker_config": ranker.config,
        "fingerprint": input_fingerprint(a),
        "summary": summary,
        "per_query": rows,
    }
    write_json(Path(a.out) / (run_id + ".json"), result)
    md = [
        "# Сравнение E0–E3",
        "",
        f"Эксперимент: {run_id}; split: {a.split}",
        "",
        "| Модель | Precision@5 | NDCG@10 |",
        "|---|---:|---:|",
    ]
    md += [f"| {v} | {m['Precision@5']:.4f} | {m['NDCG@10']:.4f} |" for v, m in summary.items()]
    if a.split == "test":
        e3 = summary["E3"]["NDCG@10"]
        e1 = summary["E1"]["NDCG@10"]
        selected_model = (
            "E3"
            if e3 > summary["E0"]["NDCG@10"] and e3 >= e1 + 0.03
            else max(["E1", "E2"], key=lambda v: summary[v]["NDCG@10"])
        )
        md += [
            "",
            f"Рекомендуемый вариант по зафиксированному правилу: {selected_model}. Веса после test не изменять.",
        ]
    Path(a.out, run_id + ".md").write_text("\n".join(md) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
