"""Quality checks on final records; invalid and missing coordinates are distinct."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

CATEGORIES = {"museum", "art", "attraction", "viewpoint", "park", "history", "theatre", "market", "other"}
REQUIRED = [
    "poi_id",
    "source_record_ids",
    "source_count",
    "city",
    "name",
    "description",
    "category",
    "tags",
    "latitude",
    "longitude",
    "opening_hours",
    "website",
    "wheelchair",
    "fee",
    "wikidata_id",
    "wikipedia_ru_title",
    "wikidata_image",
    "price_level",
    "rating",
    "freshness_score",
    "visit_duration_min",
    "visit_duration_source",
    "popularity_proxy",
    "popularity_source",
    "completeness_score",
]


def build_quality_report(raw_normalized, final, dedup_audit, quality, min_pois=500, min_categories=6):
    final = final.copy().replace(r"^\s*$", np.nan, regex=True)
    n = len(final)
    missing_columns = sorted(set(REQUIRED) - set(final.columns))
    for col in REQUIRED:
        if col not in final:
            final[col] = np.nan
    lat = pd.to_numeric(final.latitude, errors="coerce")
    lon = pd.to_numeric(final.longitude, errors="coerce")
    missing_coords = lat.isna() | lon.isna()
    invalid = (~lat.between(-90, 90) | ~lon.between(-180, 180)) & ~missing_coords
    invalid |= (final.latitude.notna() & lat.isna()) | (final.longitude.notna() & lon.isna())

    def pct(v):
        return float(v.mean() * 100) if n else 100.0

    category_missing = final.category.isna()
    outside = pd.Series(False, index=final.index)
    if quality.expected_bbox:
        x1, y1, x2, y2 = quality.expected_bbox
        outside = ~(lat.between(y1, y2) & lon.between(x1, x2)) & ~missing_coords
    gates = {
        "schema_complete": not missing_columns,
        "minimum_pois": n >= min_pois,
        "minimum_categories": final.category.dropna().nunique() >= min_categories,
        "unique_poi_id": not final.poi_id.duplicated().any() and not final.poi_id.isna().any(),
        "name_present": n > 0 and not final.name.isna().any(),
        "city_moscow": n > 0 and final.city.eq("Москва").all(),
        "coordinates_missing_within_limit": pct(missing_coords) <= quality.max_missing_coordinates_pct,
        "coordinate_ranges_valid": not invalid.any(),
        "category_missing_within_limit": pct(category_missing) <= quality.max_missing_category_pct,
        "category_valid": final.category.dropna().isin(CATEGORIES).all(),
    }
    for col, lo, hi, nullable in [
        ("popularity_proxy", 0, 1, False),
        ("completeness_score", 0, 1, False),
        ("rating", 0, 5, True),
        ("price_level", 0, 4, True),
        ("freshness_score", 0, 1, True),
    ]:
        vals = pd.to_numeric(final[col], errors="coerce")
        gates[col + "_range"] = bool((vals.between(lo, hi) | (final[col].isna() & nullable)).all())
    durations = pd.to_numeric(final.visit_duration_min, errors="coerce")
    gates["duration_positive_integer"] = bool((durations.gt(0) & durations.mod(1).eq(0)).all())
    gates["price_integer"] = bool(
        (final.price_level.isna() | pd.to_numeric(final.price_level, errors="coerce").mod(1).eq(0)).all()
    )
    gates = {k: bool(v) for k, v in gates.items()}
    return {
        "rows_before_dedup": len(raw_normalized),
        "rows_after_dedup": n,
        "removed_duplicates": len(raw_normalized) - n,
        "duplicate_poi_id": int(final.poi_id.duplicated().sum()),
        "missing_columns": missing_columns,
        "missing_count": {c: int(final[c].isna().sum()) for c in REQUIRED},
        "missing_pct": {c: pct(final[c].isna()) for c in REQUIRED},
        "category_distribution": final.category.fillna("<missing>").value_counts().to_dict(),
        "invalid_coordinates": int(invalid.sum()),
        "outside_bbox_count": int(outside.sum()),
        "coverage": {
            c: 100 - pct(final[c].isna()) for c in ["wikidata_id", "description", "opening_hours", "website"]
        },
        "warnings": {
            "description_missing_above_60pct": pct(final.description.isna()) > 60,
            "outside_bbox_above_1pct": pct(outside) > 1,
        },
        "gates": gates,
        "passed": all(gates.values()),
    }


def save_quality_report(report, json_path, md_path):
    for path in (json_path, md_path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(json_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Качество каталога POI",
        "",
        f"Статус: {'PASS' if report['passed'] else 'FAIL'}",
        "",
        f"До дедупликации: {report['rows_before_dedup']}; после: {report['rows_after_dedup']}",
        "",
        "| Проверка | Результат |",
        "|---|---|",
    ]
    lines += [f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in report["gates"].items()]
    lines += ["", "Полная статистика пропусков, категорий и покрытия — в quality_report.json."]
    Path(md_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
