from datetime import datetime, timezone
import json
from pathlib import Path
import time

import pandas as pd
import requests

from ..artifacts import sha256, write_json
from .deduplicate import deduplicate_pois
from .normalize import normalize_pois
from .osm import download_osm_raw, load_osm_raw, transform_osm
from .quality import REQUIRED, build_quality_report, save_quality_report
from .wikidata import parse_entity


def wikidata_snapshot(qids, config, cache, offline):
    qids = sorted(set(qids))
    if offline:
        if not cache.exists():
            raise FileNotFoundError(f"Не найден обязательный Wikidata cache: {cache}")
        payload = json.loads(cache.read_text(encoding="utf-8"))
        if set(qids) - set(payload["requested_ids"]):
            raise ValueError("Wikidata cache не покрывает текущий OSM snapshot")
        return payload
    payload = {"fetched_at": datetime.now(timezone.utc).isoformat(), "requested_ids": qids, "entities": {}}
    for offset in range(0, len(qids), 50):
        batch = qids[offset : offset + 50]
        for attempt in range(5):
            response = requests.get(
                config.wikidata_api_url,
                params={
                    "action": "wbgetentities",
                    "ids": "|".join(batch),
                    "languages": "ru|en",
                    "props": "labels|descriptions|claims|sitelinks",
                    "format": "json",
                },
                headers={"User-Agent": config.user_agent},
                timeout=60,
            )
            if response.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(16, 2**attempt))
                continue
            response.raise_for_status()
            body = response.json()
            if "error" in body or "entities" not in body:
                raise RuntimeError("Wikidata returned an invalid batch; snapshot not published")
            payload["entities"].update(body["entities"])
            break
        else:
            raise RuntimeError("Wikidata batch failed after retries; snapshot not published")
        time.sleep(0.1)
    write_json(cache, payload)
    return payload


def run_pipeline(config, *, offline=False, min_pois=500, min_categories=6, report_dir=Path("reports")):
    root = config.output_root
    for directory in ("raw", "processed", "final"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    report_dir = Path(report_dir)
    raw_path = root / "raw/osm_moscow.json"
    osm = load_osm_raw(raw_path) if offline else download_osm_raw(config, raw_path)
    osm_df = transform_osm(osm, config.city)
    if osm_df.empty:
        raise ValueError("OSM snapshot contains no usable POIs")
    osm_df.to_csv(root / "processed/osm_pois.csv", index=False)
    qids = sorted({v for v in osm_df.wikidata_id.dropna() if isinstance(v, str) and v.startswith("Q")})
    wd_path = root / "raw/wikidata.json"
    wd = wikidata_snapshot(qids, config, wd_path, offline)
    records = [parse_entity(qid, e) for qid, e in sorted(wd["entities"].items()) if "missing" not in e]
    enriched = (
        osm_df.merge(pd.DataFrame(records), on="wikidata_id", how="left", validate="m:1")
        if records
        else osm_df
    )
    enriched.to_csv(root / "processed/osm_wikidata_pois.csv", index=False)
    norm = normalize_pois(enriched, config)
    # Keep unnamed / invalid records in a quarantine report rather than inventing facts.
    unnamed = norm.name.isna() | norm.name.astype(str).str.strip().eq("")
    outside = pd.Series(False, index=norm.index)
    if config.quality.expected_bbox:
        x1, y1, x2, y2 = config.quality.expected_bbox
        outside = (norm.latitude.notna() & norm.longitude.notna()) & ~(
            norm.latitude.between(y1, y2) & norm.longitude.between(x1, x2)
        )
    rejected = unnamed | outside
    quarantine = norm.loc[rejected].copy()
    quarantine["rejection_reason"] = [
        "missing_name" if unnamed.loc[i] else "center_outside_moscow_bbox" for i in quarantine.index
    ]
    quarantine.to_csv(root / "processed/rejected_pois.csv", index=False)
    normalized = norm.loc[~rejected].copy()
    normalized.to_csv(root / "processed/normalized_pois.csv", index=False)
    final, audit = deduplicate_pois(normalized, config.dedup)
    for col in REQUIRED:
        if col not in final:
            final[col] = None
    final["tags"] = final["tags"].apply(
        lambda v: json.dumps(sorted(v.split("|")), ensure_ascii=False) if isinstance(v, str) else "[]"
    )
    report = build_quality_report(normalized, final, audit, config.quality, min_pois, min_categories)
    report["rows_before_quarantine"] = len(norm)
    report["quarantined_unnamed"] = int(unnamed.sum())
    report["quarantined_outside_bbox"] = int(outside.sum())
    save_quality_report(report, report_dir / "quality_report.json", report_dir / "quality_report.md")
    audit.to_csv(report_dir / "dedup_audit.csv", index=False)
    if not report["passed"]:
        raise ValueError("Quality gates failed: " + ", ".join(k for k, v in report["gates"].items() if not v))
    output = root / "final/pois.csv"
    final.to_csv(output, index=False, float_format="%.10g")
    lineage = []
    for row in final.itertuples():
        source_ids = json.loads(row.source_record_ids)
        sources = normalized[normalized.source_record_id.isin(source_ids)].sort_values(
            ["completeness_score", "source_record_id"], ascending=[False, True]
        )
        provenance = {}
        for field in ["name", "description", "website", "category", "latitude", "longitude", "opening_hours"]:
            valid = sources[sources[field].notna()]
            if not valid.empty:
                origin = valid.iloc[0]
                provider = "openstreetmap"
                osm_field = {
                    "name": "name_osm",
                    "description": "description_osm",
                    "website": "website_osm",
                }.get(field)
                if osm_field and pd.isna(origin.get(osm_field)):
                    provider = "wikidata"
                provenance[field] = {"source_record_id": origin.source_record_id, "provider": provider}
        lineage.append(
            {
                "poi_id": row.poi_id,
                "source_record_ids": source_ids,
                "field_sources": provenance,
                "heuristics": ["visit_duration_min", "completeness_score", "popularity_proxy"],
            }
        )
    write_json(root / "final/lineage.json", lineage)
    manifest = {
        "dataset_version": "moscow-" + sha256(output)[:16],
        "sha256": sha256(output),
        "raw_sha256": {"osm": sha256(raw_path), "wikidata": sha256(wd_path)},
        "poi_count": len(final),
        "config": {"city": config.city, "dedup": vars(config.dedup)},
        "source_fetched_at": {"osm": osm.get("_fetched_at"), "wikidata": wd["fetched_at"]},
    }
    write_json(root / "final/manifest.json", manifest)
    return manifest
