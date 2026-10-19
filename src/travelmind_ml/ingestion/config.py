from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DedupConfig:
    exact_name_radius_m: float = 150.0
    fuzzy_radius_m: float = 40.0
    fuzzy_name_threshold: float = 95.0


@dataclass(frozen=True)
class QualityConfig:
    max_missing_coordinates_pct: float = 1.0
    max_missing_category_pct: float = 2.0
    max_missing_description_pct: float = 60.0
    expected_bbox: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class AppConfig:
    city: str
    osm_area_wikidata_id: str
    overpass_url: str
    wikidata_api_url: str
    user_agent: str
    output_root: Path
    categories: dict[str, list[str]] = field(default_factory=dict)
    visit_duration_minutes: dict[str, int] = field(default_factory=dict)
    dedup: DedupConfig = field(default_factory=DedupConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)


def load_config(path: str | Path) -> AppConfig:
    path = Path(path)
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))

    q = raw.get("quality", {})
    bbox = q.get("expected_bbox")
    quality = QualityConfig(
        max_missing_coordinates_pct=float(q.get("max_missing_coordinates_pct", 1.0)),
        max_missing_category_pct=float(q.get("max_missing_category_pct", 2.0)),
        max_missing_description_pct=float(q.get("max_missing_description_pct", 60.0)),
        expected_bbox=tuple(map(float, bbox)) if bbox else None,
    )

    d = raw.get("dedup", {})
    dedup = DedupConfig(
        exact_name_radius_m=float(d.get("exact_name_radius_m", 150.0)),
        fuzzy_radius_m=float(d.get("fuzzy_radius_m", 40.0)),
        fuzzy_name_threshold=float(d.get("fuzzy_name_threshold", 95.0)),
    )

    return AppConfig(
        city=raw["city"],
        osm_area_wikidata_id=raw["osm_area_wikidata_id"],
        overpass_url=raw.get("overpass_url", "https://overpass-api.de/api/interpreter"),
        wikidata_api_url=raw.get("wikidata_api_url", "https://www.wikidata.org/w/api.php"),
        user_agent=raw["user_agent"],
        output_root=Path(raw.get("output_root", "data")),
        categories=raw.get("categories", {}),
        visit_duration_minutes={str(k): int(v) for k, v in raw.get("visit_duration_minutes", {}).items()},
        dedup=dedup,
        quality=quality,
    )
