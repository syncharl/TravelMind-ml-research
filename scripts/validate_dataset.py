"""Schema, coordinate and completeness preflight for a manually edited POI CSV.

This does not replace provenance, deduplication and ingestion quality gates.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import yaml
from travelmind_ml.artifacts import sha256, write_json
from travelmind_ml.data import load_pois


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pois", default="data/final/pois.csv")
    parser.add_argument("--config", default="configs/pois_moscow.yaml")
    parser.add_argument("--report", default="reports/dataset_validation.json")
    parser.add_argument("--manifest", default="data/final/manifest.json")
    a = parser.parse_args()
    pois = load_pois(a.pois)  # Pydantic validates required columns, types, value bounds, and unique poi_id
    config = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    bbox = config.get("quality", {}).get("expected_bbox")
    outside = []
    if bbox:
        west, south, east, north = bbox
        for p in pois:
            if p.latitude is not None and p.longitude is not None:
                if not (west <= p.longitude <= east and south <= p.latitude <= north):
                    outside.append({"poi_id": p.poi_id, "latitude": p.latitude, "longitude": p.longitude})
    incomplete_coords = [p.poi_id for p in pois if (p.latitude is None) != (p.longitude is None)]
    current_sha = sha256(a.pois)
    old_manifest_matches = None
    if Path(a.manifest).exists():
        old_manifest_matches = (
            json.loads(Path(a.manifest).read_text(encoding="utf-8")).get("sha256") == current_sha
        )
    report = {
        "poi_csv_sha256": current_sha,
        "count": len(pois),
        "category_counts": dict(sorted(Counter(p.category for p in pois).items())),
        "without_description": sum(not p.description for p in pois),
        "without_opening_hours": sum(not p.opening_hours for p in pois),
        "without_complete_coordinates": sum(p.latitude is None or p.longitude is None for p in pois),
        "partial_coordinates": incomplete_coords,
        "expected_bbox": bbox,
        "outside_expected_bbox": outside,
        "old_ingestion_manifest_matches": old_manifest_matches,
        "passed_preflight": not incomplete_coords and not outside,
        "limitations": "Schema/geographic consistency only; this is not a refreshed ingestion quality or provenance report",
    }
    write_json(a.report, report)
    print(
        f"POI validation: {len(pois)} rows; outside bbox {len(outside)}; partial coordinates {len(incomplete_coords)}"
    )
    print(f"Stale ingestion manifest: {old_manifest_matches is False}; report: {a.report}")
    if not report["passed_preflight"]:
        raise SystemExit("Dataset preflight failed: inspect report before upgrade")


if __name__ == "__main__":
    main()
