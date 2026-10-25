"""Post-hoc analysis of saved v1 results; never imports or invokes a ranker."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REPORTS = {
    "dev_initial_earlier_labels": "reports/experiments/v1/exp_aae40284efc7.json",
    "dev_final": "reports/experiments/v1/exp_8a0916fa39a3.json",
    "dev_initial_control": "reports/experiments/v1/baseline_control/exp_a8b3600b8e5a.json",
    "dev_candidate_control": "reports/experiments/v1/candidate_control/exp_13c9f942e89d.json",
    "test_final": "reports/experiments/v1/exp_f7dc9eff9576.json",
}
METRICS = ("NDCG@10", "Precision@5")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint_check(path, expected, source_root=None):
    normalized = path.replace("\\", "/")
    local = (source_root or ROOT) / normalized
    raw = local.read_bytes() if local.is_file() else None
    actual = hashlib.sha256(raw).hexdigest() if raw is not None else None
    lf = raw.replace(b"\r\n", b"\n") if raw is not None else None
    lf_hash = hashlib.sha256(lf).hexdigest() if lf is not None else None
    crlf_hash = hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest() if lf is not None else None
    return {
        "path": normalized,
        "expected": expected,
        "actual": actual,
        "lf_sha256": lf_hash,
        "crlf_sha256": crlf_hash,
        "raw_matches": actual == expected,
        "classification": "exact"
        if actual == expected
        else ("line_endings_only" if expected in (lf_hash, crlf_hash) else "content_differs_or_missing"),
    }


def paired_values(rows, metric, left="E2", right="E3"):
    """Align by ID, fail closed on duplicate or missing members of a pair."""
    indexed = {left: {}, right: {}}
    for row in rows:
        model = row["experiment"]
        if model not in indexed:
            continue
        query_id = row["query_id"]
        if query_id in indexed[model]:
            raise ValueError(f"Duplicate {model}/{query_id}")
        value = float(row[metric])
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid {metric}: {value}")
        indexed[model][query_id] = value
    if not indexed[left] or indexed[left].keys() != indexed[right].keys():
        raise ValueError("Paired models must contain the same nonempty query set")
    query_ids = sorted(indexed[left])
    return (
        query_ids,
        np.array([indexed[left][q] for q in query_ids]),
        np.array([indexed[right][q] for q in query_ids]),
    )


def paired_bootstrap(left, right, seed=42, resamples=20000):
    """Percentile 95% CI for mean(right-left), resampling complete query pairs."""
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if left.ndim != 1 or left.shape != right.shape or not left.size:
        raise ValueError("Expected equally sized nonempty vectors")
    if not np.isfinite(left).all() or not np.isfinite(right).all() or resamples < 1:
        raise ValueError("Expected finite values and positive resample count")
    delta = right - left
    rng = np.random.default_rng(seed)
    sampled_means = delta[rng.integers(0, len(delta), size=(resamples, len(delta)))].mean(axis=1)
    interval = np.quantile(sampled_means, [0.025, 0.975], method="linear")
    ties = np.isclose(delta, 0, rtol=0, atol=1e-12)
    return {
        "n_profiles": len(delta),
        "mean_left": float(left.mean()),
        "mean_right": float(right.mean()),
        "mean_delta_right_minus_left": float(delta.mean()),
        "median_delta": float(np.median(delta)),
        "ci95_percentile": interval.tolist(),
        "wins_right": int(((delta > 0) & ~ties).sum()),
        "wins_left": int(((delta < 0) & ~ties).sum()),
        "ties": int(ties.sum()),
        "seed": seed,
        "resamples": resamples,
    }


def annotation_summary(judgements, adjudications, profiles, pois):
    grouped = defaultdict(list)
    for row in judgements:
        grouped[(row["query_id"], row["poi_id"])].append(row)
    decisions = {(r["query_id"], r["poi_id"]): r for r in adjudications}
    duplicates = Counter((r["query_id"], r["poi_id"], r["annotator_id"]) for r in judgements)
    repeated = {k: rows for k, rows in grouped.items() if len({r["annotator_id"] for r in rows}) >= 2}
    conflicts = {k: rows for k, rows in grouped.items() if len({r["relevance"] for r in rows}) > 1}
    deltas = [abs(int(rows[0]["relevance"]) - int(rows[1]["relevance"])) for rows in repeated.values()]
    by_profile = {}
    for q in sorted(profiles):
        pairs = [k for k in grouped if k[0] == q]
        by_profile[q] = {
            "unique_pairs": len(pairs),
            "repeated_pairs": sum(k in repeated for k in pairs),
            "disagreement_pairs": sum(k in conflicts for k in pairs),
        }
    return {
        "raw_rows": len(judgements),
        "unique_pairs": len(grouped),
        "annotator_ids": sorted({r["annotator_id"] for r in judgements}),
        "rows_per_annotator": dict(sorted(Counter(r["annotator_id"] for r in judgements).items())),
        "raw_grade_distribution": dict(sorted(Counter(r["relevance"] for r in judgements).items())),
        "repeated_pairs_distinct_annotator_ids": len(repeated),
        "repeated_fraction": len(repeated) / len(grouped),
        "max_ratings_per_pair": max(map(len, grouped.values())),
        "duplicate_pair_annotator_rows": sum(v - 1 for v in duplicates.values() if v > 1),
        "disagreement_pairs": len(conflicts),
        "exact_agreement_on_repeated_pairs": sum(d == 0 for d in deltas) / len(deltas),
        "mean_absolute_grade_difference_on_repeated_pairs": float(np.mean(deltas)),
        "grade_difference_distribution_on_repeated_pairs": dict(sorted(Counter(deltas).items())),
        "adjudication_rows": len(adjudications),
        "duplicate_adjudication_pairs": len(adjudications) - len(decisions),
        "unresolved_conflict_pairs": [list(k) for k in sorted(conflicts.keys() - decisions.keys())],
        "adjudications_outside_conflicts": [list(k) for k in sorted(decisions.keys() - conflicts.keys())],
        "adjudicator_also_original_annotator_pairs": sum(
            d["annotator_id"] in {r["annotator_id"] for r in grouped.get(k, [])} for k, d in decisions.items()
        ),
        "unknown_profile_rows": sum(r["query_id"] not in profiles for r in judgements),
        "unknown_poi_rows": sum(r["poi_id"] not in pois for r in judgements),
        "by_profile": by_profile,
        "limitations": [
            "Anonymous IDs alone cannot verify separate people, blinding or annotation chronology.",
            "Agreement describes the repeated subset, not all pairs; selection may be nonrandom.",
            "Adjudication is stored separately; this analysis never replaces raw ratings.",
        ],
    }


def catalog_summary(pois):
    rows = list(pois.values())
    estimated, derived = Counter(), Counter()
    for row in rows:
        per_row = {"estimated": set(), "derived": set()}
        for tag in json.loads(row["tags"]):
            for kind in per_row:
                prefix = f"enrichment:{kind}="
                if tag.startswith(prefix):
                    per_row[kind].update(part.split(":", 1)[0] for part in tag[len(prefix) :].split(","))
        estimated.update(per_row["estimated"])
        derived.update(per_row["derived"])
    numeric = {}
    for name in ("price_level", "freshness_score", "popularity_proxy", "visit_duration_min"):
        values = np.array([float(r[name]) for r in rows if r[name].strip()])
        numeric[name] = {
            "nonmissing": len(values),
            "unique_values": len(set(values)),
            "zero_count": int((values == 0).sum()),
            "min": float(values.min()),
            "median": float(np.median(values)),
            "max": float(values.max()),
        }
    return {
        "poi_count": len(rows),
        "blank_fields": {field: sum(not r[field].strip() for r in rows) for field in rows[0]},
        "category_counts": dict(sorted(Counter(r["category"] for r in rows).items())),
        "estimated_fields_from_tags": dict(sorted(estimated.items())),
        "derived_fields_from_tags": dict(sorted(derived.items())),
        "numeric_fields": numeric,
        "visit_duration_sources": dict(sorted(Counter(r["visit_duration_source"] for r in rows).items())),
        "popularity_sources": dict(sorted(Counter(r["popularity_source"] for r in rows).items())),
        "limitations": [
            "Filled or tagged fields do not establish current prices, opening hours or real popularity.",
            "Tags are self-reported provenance; external source correctness was not reverified.",
            "No saved ranked POI IDs or feature breakdowns in per_query: no causal feature attribution.",
        ],
    }


def build_analysis(seed=42, resamples=20000, source_root=None):
    source_root = source_root or ROOT
    reports = {name: read_json(source_root / path) for name, path in REPORTS.items()}
    snapshot = source_root / "data/benchmarks/v1"
    profiles = {r["query_id"]: r for r in read_csv(snapshot / "profiles.csv")}
    pois = {r["poi_id"]: r for r in read_csv(snapshot / "pois.csv")}
    split = read_json(snapshot / "split.json")
    fingerprints = {}
    for name, report in reports.items():
        fingerprints[name] = [
            fingerprint_check(path, expected, source_root) for path, expected in report["fingerprint"].items()
        ]
        for model in ("E0", "E1", "E2", "E3"):
            rows = [r for r in report["per_query"] if r["experiment"] == model]
            ids = [r["query_id"] for r in rows]
            if len(set(ids)) != len(ids) or set(ids) != set(split[report["split"]]):
                raise ValueError(f"Unexpected profiles in {name}/{model}")
            for metric in METRICS:
                if not np.isclose(np.mean([r[metric] for r in rows]), report["summary"][model][metric]):
                    raise ValueError(f"Summary does not match per_query in {name}/{model}/{metric}")
    for name in ("dev_final", "test_final", "dev_initial_control", "dev_candidate_control"):
        if any(row["classification"] == "content_differs_or_missing" for row in fingerprints[name]):
            raise ValueError(f"Final/control evidence no longer matches snapshot: {name}")

    contrasts, per_profile, groups = {}, [], []
    for part in ("dev", "test"):
        report = reports[f"{part}_final"]
        contrasts[part] = {}
        for metric in METRICS:
            ids, left, right = paired_values(report["per_query"], metric)
            contrasts[part][metric] = paired_bootstrap(left, right, seed, resamples)
            for q, a, b in zip(ids, left, right, strict=True):
                p = profiles[q]
                per_profile.append(
                    {
                        "split": part,
                        "query_id": q,
                        "metric": metric,
                        "E2": float(a),
                        "E3": float(b),
                        "delta_E3_minus_E2": float(b - a),
                        "interests": " | ".join(json.loads(p["interests"])),
                        "budget_level": p["budget_level"],
                        "pace": p["pace"],
                    }
                )
        for field in ("interests", "budget_level", "pace"):
            grouped = defaultdict(list)
            for row in per_profile:
                if row["split"] == part and row["metric"] == "NDCG@10":
                    grouped[row[field]].append(row)
            for value, rows in sorted(grouped.items()):
                groups.append(
                    {
                        "split": part,
                        "field": field,
                        "value": value,
                        "n_profiles": len(rows),
                        "query_ids": [r["query_id"] for r in rows],
                        "mean_delta_E3_minus_E2": float(np.mean([r["delta_E3_minus_E2"] for r in rows])),
                    }
                )

    control_rows = [
        dict(r, experiment="E2")
        for r in reports["dev_initial_control"]["per_query"]
        if r["experiment"] == "E3"
    ]
    control_rows += [r for r in reports["dev_candidate_control"]["per_query"] if r["experiment"] == "E3"]
    control = {
        metric: paired_bootstrap(*paired_values(control_rows, metric)[1:], seed, resamples)
        for metric in METRICS
    }
    canonical = [
        "profiles.csv",
        "pois.csv",
        "judgements.csv",
        "adjudication.csv",
        "split.json",
        "manifest.json",
    ]
    paths = list(REPORTS.values()) + [f"data/benchmarks/v1/{name}" for name in canonical]
    paths += ["reports/dataset_validation.json", "reports/v1_final_coverage.json"]
    analysis = {
        "schema_version": "travelmind-v1-posthoc-analysis-1",
        "status": "post_hoc_saved_outputs_only",
        "inference_performed": False,
        "holdout_reexecuted": False,
        "bootstrap": {
            "unit": "profile",
            "method": "paired percentile 95%",
            "seed": seed,
            "resamples": resamples,
            "rng": "numpy.default_rng/PCG64",
            "numpy_version": np.__version__,
        },
        "analysis_code_sha256": sha256(ROOT / "scripts/analyze_v1.py"),
        "sources_sha256": {path: sha256(source_root / path) for path in sorted(paths)},
        "report_fingerprint_checks": fingerprints,
        "e2_e3": contrasts,
        "e3_dev_control_candidate_minus_initial": control,
        "subgroups_exploratory_ndcg": groups,
        "per_profile": per_profile,
        "annotations": annotation_summary(
            read_csv(snapshot / "judgements.csv"), read_csv(snapshot / "adjudication.csv"), profiles, pois
        ),
        "catalog": catalog_summary(pois),
        "archived_dataset_validation": read_json(source_root / "reports/dataset_validation.json"),
        "archived_coverage": read_json(source_root / "reports/v1_final_coverage.json"),
        "limitations": [
            "Post-hoc intervals do not preregister v1 or select a production winner.",
            "12 synthetic test profiles; template-related profiles may violate independent sampling.",
            "Percentile bootstrap is descriptive conditional on this sample, not a population guarantee.",
            "No adjustment for exploratory subgroups or model/weight search on dev.",
            "Earlier initial dev report used different labels; use controls for candidate-minus-initial.",
            "Archived latency is not a new benchmark or end-to-end user planning time.",
        ],
    }
    return analysis


def render_markdown(a):
    lines = [
        "# Post-hoc анализ TravelMind v1",
        "",
        "Сгенерирован `scripts/analyze_v1.py` из сохранённых JSON и CSV. "
        "Inference и повторный запуск test не выполнялись. Хеши источников — в `analysis.json`.",
        "",
        "## Парное сравнение E3 − E2",
        "",
        "95% percentile bootstrap: 20 000 выборок профилей с возвращением, seed=42. "
        "Обе модели всегда используют одни и те же выбранные профили.",
        "",
        "| Split | Метрика | n | E2 | E3 | Δ E3−E2 | 95% CI | Победы E3/E2/ничьи |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for split, metrics in a["e2_e3"].items():
        for metric, m in metrics.items():
            lo, hi = m["ci95_percentile"]
            lines.append(
                f"| {split} | {metric} | {m['n_profiles']} | {m['mean_left']:.6f} | {m['mean_right']:.6f} | {m['mean_delta_right_minus_left']:+.6f} | [{lo:+.6f}; {hi:+.6f}] | {m['wins_right']}/{m['wins_left']}/{m['ties']} |"
            )
    lines += [
        "",
        "Интервалы описывают неопределённость на данном небольшом синтетическом наборе. "
        "Повторяющиеся шаблоны профилей могут нарушать независимость; bootstrap этого не исправляет. "
        "Dev использовался для настройки, поэтому его интервал не доказывает переносимость улучшения.",
        "",
        "## Профили и величина ошибок",
        "",
        "Результаты для всех 40 профилей доступны в `analysis.csv` (по две метрики на профиль). "
        "Ниже test отсортирован по Δ NDCG; групповые срезы в JSON являются поисковым анализом.",
        "",
        "| Профиль | Интересы | E2 | E3 | Δ NDCG |",
        "|---|---|---:|---:|---:|",
    ]
    rows = [r for r in a["per_profile"] if r["split"] == "test" and r["metric"] == "NDCG@10"]
    for row in sorted(rows, key=lambda r: r["delta_E3_minus_E2"]):
        interests = row["interests"].replace(" | ", ", ")
        lines.append(
            f"| {row['query_id']} | {interests} | {row['E2']:.6f} | {row['E3']:.6f} | {row['delta_E3_minus_E2']:+.6f} |"
        )
    control = a["e3_dev_control_candidate_minus_initial"]["NDCG@10"]
    labels, catalog = a["annotations"], a["catalog"]
    lines += [
        "",
        "## Контроль версии разметки",
        "",
        f"При одинаковой финальной dev-разметке E3: {control['mean_left']:.6f} → {control['mean_right']:.6f} NDCG@10; "
        f"Δ={control['mean_delta_right_minus_left']:+.6f}, улучшены {control['wins_right']} профиля, ухудшены {control['wins_left']}. "
        "Использованы `baseline_control` и `candidate_control`. Ранний `exp_aae40284efc7` имеет иные хеши разметки "
        "и не является контролем на финальном наборе.",
        "",
        "## Разметка и данные",
        "",
        f"- {labels['raw_rows']} исходных оценок; {labels['unique_pairs']} уникальных пар; "
        f"{labels['repeated_pairs_distinct_annotator_ids']} повторно оценённых пар ({labels['repeated_fraction']:.1%}).",
        f"- {labels['disagreement_pairs']} расхождений; согласие на повторном поднаборе "
        f"{labels['exact_agreement_on_repeated_pairs']:.2%}; {labels['adjudication_rows']} решений adjudication; "
        f"неразрешённых конфликтов: {len(labels['unresolved_conflict_pairs'])}.",
        f"- В {labels['adjudicator_also_original_annotator_pairs']} случаях ID арбитра совпадает с одним из исходных оценщиков. "
        "CSV не подтверждает независимость людей или слепой порядок предъявления.",
        f"- {catalog['poi_count']} POI; пустых description/opening_hours: "
        f"{catalog['blank_fields']['description']}/{catalog['blank_fields']['opening_hours']}. "
        f"Но estimated price_level: {catalog['estimated_fields_from_tags'].get('price_level', 0)}, "
        f"estimated opening_hours: {catalog['estimated_fields_from_tags'].get('opening_hours', 0)}, "
        f"derived description: {catalog['derived_fields_from_tags'].get('description', 0)}.",
        "- Поля missingness, распределения признаков, категории и provenance tags подробно сохранены в JSON. "
        "Нулевые пропуски после enrichment не означают достоверные цены и часы работы.",
        "- Архивный dataset-validation подтверждает schema/geography preflight, но сам сообщает "
        "`old_ingestion_manifest_matches: false`. Полная актуальность источников не установлена.",
        "",
        "## Следующая проверяемая гипотеза",
        "",
        "Сильные отрицательные отклонения E3 на части профилей совместимы с искажением "
        "семантического ранжирования контекстными прокси. Это объяснение ещё не проверено: "
        "сохранённые per_query не содержат POI-ранги и score breakdown. Для v2 нужны новые независимые "
        "профили, журнал provenance, feature ablations на dev и слепая разметка до единственного test.",
        "",
        "Выбор модели v1 задним числом не меняется. Эти результаты не подтверждают пользовательскую "
        "экономию времени или качество полного маршрута; см. `docs/product/pilot-protocol.md`.",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=ROOT,
        help="Repository or restored source archive containing reports and data/benchmarks/v1",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiments/v1")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    source_root = args.source_root.resolve()
    protected = [root / name for root in (ROOT, source_root) for name in ("reports", "data", "configs")]
    if any(output.is_relative_to(path.resolve()) for path in protected):
        parser.error("Analysis output must not overwrite archived reports, data or configs")
    analysis = build_analysis(source_root=source_root)
    output.mkdir(parents=True, exist_ok=True)
    (output / "analysis.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (output / "analysis.md").write_text(render_markdown(analysis), encoding="utf-8", newline="\n")
    with (output / "analysis.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(analysis["per_profile"][0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(analysis["per_profile"])
    print(f"Saved analysis.json, analysis.md, analysis.csv in {output}")


if __name__ == "__main__":
    main()
