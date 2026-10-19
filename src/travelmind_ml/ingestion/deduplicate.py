from __future__ import annotations

import math
import json
import uuid
from collections import defaultdict
from typing import Any

import pandas as pd
from rapidfuzz.fuzz import WRatio

from .config import DedupConfig


EARTH_RADIUS_M = 6_371_008.8
NAMESPACE = uuid.UUID("15543d78-3bd7-4cad-8ea1-7bc0300b60b2")


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def _valid_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value.lower() != "nan"


def _grid_xy(lat: float, lon: float, lat0_rad: float) -> tuple[float, float]:
    y = lat * 110_540.0
    x = lon * 111_320.0 * math.cos(lat0_rad)
    return x, y


def _dedup_edges(df: pd.DataFrame, config: DedupConfig) -> tuple[UnionFind, list[dict[str, Any]]]:
    n = len(df)
    uf = UnionFind(n)
    audit: list[dict[str, Any]] = []

    # Rule 1: same Wikidata entity is a strong identity signal.
    wd_groups: dict[str, list[int]] = defaultdict(list)
    for idx, value in df.get("wikidata_id", pd.Series(index=df.index, dtype="object")).items():
        if _valid_str(value):
            wd_groups[str(value)].append(idx)

    for qid, indices in wd_groups.items():
        first = indices[0]
        for other in indices[1:]:
            if uf.union(first, other):
                audit.append(
                    {
                        "left_index": first,
                        "right_index": other,
                        "reason": "same_wikidata_id",
                        "wikidata_id": qid,
                        "distance_m": None,
                        "name_similarity": None,
                    }
                )

    # Rule 2/3: spatially-near + exact/fuzzy normalized name.
    valid_coord = df["latitude"].notna() & df["longitude"].notna()
    if not valid_coord.any():
        return uf, audit

    lat0 = math.radians(float(df.loc[valid_coord, "latitude"].median()))
    cell = max(config.exact_name_radius_m, config.fuzzy_radius_m)
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)

    for idx in df.index[valid_coord]:
        x, y = _grid_xy(float(df.at[idx, "latitude"]), float(df.at[idx, "longitude"]), lat0)
        buckets[(math.floor(x / cell), math.floor(y / cell))].append(idx)

    seen_pairs: set[tuple[int, int]] = set()
    for (bx, by), indices in buckets.items():
        candidate_indices: list[int] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                candidate_indices.extend(buckets.get((bx + dx, by + dy), []))

        for i in indices:
            name_i = str(df.at[i, "normalized_name"] or "")
            if not name_i:
                continue
            for j in candidate_indices:
                if j <= i:
                    continue
                pair = (i, j)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)

                lat1, lon1 = float(df.at[i, "latitude"]), float(df.at[i, "longitude"])
                lat2, lon2 = float(df.at[j, "latitude"]), float(df.at[j, "longitude"])
                distance = haversine_m(lat1, lon1, lat2, lon2)

                name_j = str(df.at[j, "normalized_name"] or "")
                if not name_j:
                    continue

                if name_i == name_j and distance <= config.exact_name_radius_m:
                    if uf.union(i, j):
                        audit.append(
                            {
                                "left_index": i,
                                "right_index": j,
                                "reason": "exact_name_nearby",
                                "wikidata_id": None,
                                "distance_m": round(distance, 2),
                                "name_similarity": 100.0,
                            }
                        )
                    continue

                if distance <= config.fuzzy_radius_m:
                    similarity = float(WRatio(name_i, name_j))
                    if similarity >= config.fuzzy_name_threshold and uf.union(i, j):
                        audit.append(
                            {
                                "left_index": i,
                                "right_index": j,
                                "reason": "fuzzy_name_nearby",
                                "wikidata_id": None,
                                "distance_m": round(distance, 2),
                                "name_similarity": round(similarity, 2),
                            }
                        )

    return uf, audit


def _first_non_null(group: pd.DataFrame, column: str) -> Any:
    if column not in group.columns:
        return pd.NA
    values = group[column]
    values = values[values.notna()]
    if values.empty:
        return pd.NA
    return values.iloc[0]


def _join_unique(group: pd.DataFrame, column: str) -> str | pd.NA:
    if column not in group.columns:
        return pd.NA
    values: set[str] = set()
    for value in group[column].dropna():
        if isinstance(value, str):
            values.update(v.strip() for v in value.split("|") if v.strip())
        else:
            values.add(str(value))
    return "|".join(sorted(values)) if values else pd.NA


def _stable_poi_id(group: pd.DataFrame) -> str:
    source_ids = sorted(str(v) for v in group["source_record_id"].dropna())
    if not source_ids:
        # Should never happen for OSM-based ingestion, but keep deterministic fallback.
        seed = f"{group.iloc[0].get('name', '')}:{group.iloc[0].get('latitude', '')}:{group.iloc[0].get('longitude', '')}"
    else:
        seed = source_ids[0]
    return "poi_" + uuid.uuid5(NAMESPACE, seed).hex[:16]


def deduplicate_pois(df: pd.DataFrame, config: DedupConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    if df.empty:
        return df.copy(), pd.DataFrame()

    work = df.sort_values("source_record_id").reset_index(drop=True).copy()
    uf, audit_rows = _dedup_edges(work, config)
    work["_cluster"] = [uf.find(i) for i in range(len(work))]

    output_rows: list[dict[str, Any]] = []

    for _, group in work.groupby("_cluster", sort=False):
        # Prefer the most complete record as field source, then stable source id ordering.
        group = group.sort_values(
            ["completeness_score", "source_record_id"],
            ascending=[False, True],
            na_position="last",
        )

        row: dict[str, Any] = {}
        row["poi_id"] = _stable_poi_id(group)
        row["source_record_ids"] = json.dumps(sorted(set(group.source_record_id)), ensure_ascii=False)
        row["source_count"] = int(len(group))

        scalar_columns = [
            "city",
            "name",
            "description",
            "category",
            "latitude",
            "longitude",
            "opening_hours",
            "website",
            "wheelchair",
            "fee",
            "operator",
            "wikidata_id",
            "wikipedia_osm",
            "wikipedia_ru_title",
            "wikipedia_en_title",
            "wikidata_image",
            "wikidata_commons_category",
            "price_level",
            "rating",
            "freshness_score",
            "visit_duration_min",
            "visit_duration_source",
            "popularity_proxy",
            "popularity_source",
            "fetched_at",
            "osm_timestamp",
            "wikidata_lastrevid",
            "wikidata_sitelinks",
        ]
        for col in scalar_columns:
            row[col] = _first_non_null(group, col)

        row["tags"] = _join_unique(group, "tags")
        row["normalized_name"] = _first_non_null(group, "normalized_name")
        row["completeness_score"] = max(float(v) for v in group["completeness_score"].fillna(0))
        output_rows.append(row)

    final = pd.DataFrame(output_rows)
    final = final.sort_values(["category", "name", "poi_id"], na_position="last").reset_index(drop=True)

    audit = pd.DataFrame(
        audit_rows,
        columns=["left_index", "right_index", "reason", "wikidata_id", "distance_m", "name_similarity"],
    )
    if not audit.empty:
        audit["left_source_record_id"] = audit["left_index"].map(work["source_record_id"])
        audit["right_source_record_id"] = audit["right_index"].map(work["source_record_id"])

    for c in ["left_source_record_id", "right_source_record_id"]:
        if c not in audit:
            audit[c] = pd.Series(dtype="str")
    return final, audit
