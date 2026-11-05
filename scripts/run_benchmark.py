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
    confirm_selection,
    select_model,
    SELECTION_POLICY,
)
from travelmind_ml.artifacts import write_json

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    add_arguments(p)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--freeze-file", default="reports/benchmark_freeze.json")
    p.add_argument("--dev-report", help="Complete dev JSON from the same inputs, required for --freeze")
    p.add_argument("--out", default="reports/experiments")
    a = p.parse_args()
    if a.freeze:
        freeze(a)
        print("Frozen before test")
        raise SystemExit(0)
    pois, matrix, meta, profiles, split, labels, ranker = benchmark_inputs(a)
    selected = {q: profiles[q] for q in split[a.split]}
    if a.split == "test":
        frozen = claim_test(a)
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
    if a.split == "dev":
        result["selection"] = {
            "selected_on": "dev",
            "selected_model": select_model(summary),
            "policy": SELECTION_POLICY,
        }
    else:
        result["selection"] = frozen.get("selection")
        result["test_confirmation"] = confirm_selection(summary, frozen)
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
    if a.split == "dev":
        md += [
            "",
            f"Выбор по dev: {result['selection']['selected_model']}. "
            "Порог NDCG@10 = 0.03; порядок сложности E0 < E1 < E2 < E3. "
            "При отставании от лучшей модели строго менее 0.03 предпочтительна простая модель; "
            "при ровно 0.03 допускается усложнение. Зафиксируйте этот отчёт до test.",
        ]
    elif result["selection"]:
        md += [
            "",
            f"Зафиксированный выбор по dev: {result['selection']['selected_model']}. "
            f"Проверка на test: {result['test_confirmation']['status']}. "
            "Test не выбирает новую модель. Веса после test не изменять.",
        ]
    else:
        md += ["", "Legacy freeze не содержит выбора по dev; выбор модели по test не выполняется."]
    md += [
        "",
        "Для E0/E1 semantic в breakdown равен 0 (признак не вычислялся). "
        "Latency измеряет recommend без загрузки модели и артефактов. "
        "Порог 0.03 — инженерное правило, а не статистическая значимость.",
    ]
    Path(a.out, run_id + ".md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
