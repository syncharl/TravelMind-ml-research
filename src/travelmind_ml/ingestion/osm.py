from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from .config import AppConfig


def build_overpass_query(config: AppConfig) -> str:
    filters: list[str] = []

    for key, values in config.categories.items():
        if values == ["*"]:
            filters.append(f'nwr["{key}"](area.searchArea);')
        else:
            regex = "|".join(values)
            filters.append(f'nwr["{key}"~"^({regex})$"](area.searchArea);')

    body = "\n  ".join(filters)

    return f"""
[out:json][timeout:180];
area["wikidata"="{config.osm_area_wikidata_id}"]["boundary"="administrative"]->.searchArea;
(
  {body}
);
out center meta;
""".strip()


def _request_with_retries(
    url: str,
    *,
    data: dict[str, Any],
    headers: dict[str, str],
    timeout: int = 240,
    max_attempts: int = 5,
) -> requests.Response:
    last_error: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            response = requests.post(url, data=data, headers=headers, timeout=timeout)

            if response.status_code in {429, 406}:
                wait = max(30, 2**attempt)
                time.sleep(wait)
                continue

            if 500 <= response.status_code < 600:
                time.sleep(min(30, 2**attempt))
                continue

            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            last_error = exc
            if attempt == max_attempts:
                break
            time.sleep(min(30, 2**attempt))

    if last_error:
        raise RuntimeError(f"Overpass request failed after {max_attempts} attempts") from last_error
    raise RuntimeError(f"Overpass request failed after {max_attempts} attempts")


def download_osm_raw(config: AppConfig, output_path: str | Path) -> dict[str, Any]:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    query = build_overpass_query(config)
    response = _request_with_retries(
        config.overpass_url,
        data={"data": query},
        headers={
            "User-Agent": config.user_agent,
            "Accept": "application/json",
        },
    )
    payload = response.json()
    if payload.get("remark") or "elements" not in payload:
        raise RuntimeError("Incomplete Overpass response")
    payload["_fetched_at"] = datetime.now(timezone.utc).isoformat()
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return payload


def load_osm_raw(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _coordinates(element: dict[str, Any]) -> tuple[float | None, float | None]:
    if element.get("type") == "node":
        return element.get("lat"), element.get("lon")

    center = element.get("center") or {}
    return center.get("lat"), center.get("lon")


def _category_from_tags(tags: dict[str, str]) -> str:
    tourism = tags.get("tourism")
    leisure = tags.get("leisure")
    amenity = tags.get("amenity")

    if tourism == "museum":
        return "museum"
    if tourism in {"gallery", "artwork"}:
        return "art"
    if tourism == "viewpoint":
        return "viewpoint"
    if tourism == "attraction":
        return "attraction"
    if leisure in {"park", "garden"}:
        return "park"
    if amenity == "theatre":
        return "theatre"
    if amenity == "arts_centre":
        return "art"
    if amenity == "marketplace":
        return "market"
    if tags.get("historic"):
        return "history"
    return "other"


def _pipe(values: list[str | None]) -> str | None:
    clean = sorted({v.strip() for v in values if isinstance(v, str) and v.strip()})
    return "|".join(clean) if clean else None


def transform_osm(payload: dict[str, Any], city: str) -> pd.DataFrame:
    fetched_at = payload.get("_fetched_at", payload.get("osm3s", {}).get("timestamp_osm_base"))
    rows: list[dict[str, Any]] = []

    for element in payload.get("elements", []):
        tags: dict[str, str] = element.get("tags") or {}
        lat, lon = _coordinates(element)

        name = tags.get("name:ru") or tags.get("name") or tags.get("official_name")
        if not name and not tags.get("wikidata"):
            continue

        osm_type = element.get("type")
        osm_id = element.get("id")

        tags_for_recsys = [
            tags.get("tourism"),
            tags.get("historic"),
            tags.get("amenity"),
            tags.get("leisure"),
            tags.get("architecture"),
            tags.get("artwork_type"),
        ]

        rows.append(
            {
                "source_record_id": f"osm:{osm_type}:{osm_id}",
                "source": "openstreetmap",
                "city": city,
                "name_osm": name,
                "name_ru_osm": tags.get("name:ru"),
                "official_name_osm": tags.get("official_name"),
                "latitude": float(lat) if lat is not None else None,
                "longitude": float(lon) if lon is not None else None,
                "category_osm": _category_from_tags(tags),
                "tags_osm": _pipe(tags_for_recsys),
                "description_osm": tags.get("description:ru") or tags.get("description"),
                "opening_hours": tags.get("opening_hours"),
                "website_osm": tags.get("website") or tags.get("contact:website"),
                "wikidata_id": tags.get("wikidata"),
                "wikipedia_osm": tags.get("wikipedia"),
                "wheelchair": tags.get("wheelchair"),
                "fee": tags.get("fee"),
                "operator": tags.get("operator"),
                "osm_tourism": tags.get("tourism"),
                "osm_historic": tags.get("historic"),
                "osm_amenity": tags.get("amenity"),
                "osm_leisure": tags.get("leisure"),
                "osm_version": element.get("version"),
                "osm_timestamp": element.get("timestamp"),
                "fetched_at": fetched_at,
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["name_osm", "source_record_id"]).reset_index(drop=True)
    return df
