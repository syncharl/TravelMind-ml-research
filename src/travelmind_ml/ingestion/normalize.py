from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

from .config import AppConfig


_WS = re.compile(r"\s+")
_NON_WORD = re.compile(r"[\W_]+", flags=re.UNICODE)


def normalize_name(value: object) -> str:
    if not isinstance(value, str):
        return ""
    value = unicodedata.normalize("NFKC", value).lower().replace("ё", "е")
    value = _NON_WORD.sub(" ", value)
    value = _WS.sub(" ", value).strip()
    return value


def _coalesce(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    result = pd.Series(pd.NA, index=df.index, dtype="object")
    for col in columns:
        if col in df.columns:
            result = result.fillna(df[col])
    return result


def _price_level_from_fee(value: object) -> float | None:
    if not isinstance(value, str):
        return None
    value = value.strip().lower()
    if value in {"no", "false", "0", "free"}:
        return 0.0
    return None


def normalize_pois(df: pd.DataFrame, config: AppConfig) -> pd.DataFrame:
    out = df.copy().replace(r"^\s*$", pd.NA, regex=True)

    out["name"] = _coalesce(out, ["name_ru_osm", "name_osm", "wikidata_label"])
    out["description"] = _coalesce(out, ["description_osm", "wikidata_description"])
    out["website"] = _coalesce(out, ["website_osm", "wikidata_website"])
    out["category"] = _coalesce(out, ["category_osm"]).fillna("other")
    out["tags"] = _coalesce(out, ["tags_osm"])

    out["normalized_name"] = out["name"].map(normalize_name)
    out["price_level"] = out.get("fee", pd.Series(index=out.index, dtype="object")).map(_price_level_from_fee)

    durations = config.visit_duration_minutes
    out["visit_duration_min"] = out["category"].map(durations).fillna(durations.get("other", 60)).astype(int)
    out["visit_duration_source"] = "category_heuristic_v1"

    sitelinks_source = (
        out["wikidata_sitelinks"]
        if "wikidata_sitelinks" in out.columns
        else pd.Series(0, index=out.index, dtype="float64")
    )
    sitelinks = pd.to_numeric(sitelinks_source, errors="coerce").fillna(0)
    raw_pop = np.log1p(sitelinks.astype(float))
    max_pop = float(raw_pop.max()) if len(raw_pop) else 0.0
    out["popularity_proxy"] = raw_pop / max_pop if max_pop > 0 else 0.0
    out["popularity_source"] = "wikidata_sitelinks_log1p"

    # Avoid inventing ratings/freshness. Unknown stays null until a source exists.
    out["rating"] = pd.NA
    out["freshness_score"] = pd.NA

    # Useful for debugging and quality monitoring.
    fields = ["name", "latitude", "longitude", "category", "description", "website", "opening_hours"]
    present = pd.DataFrame({f: out[f].notna() if f in out.columns else False for f in fields})
    out["completeness_score"] = present.mean(axis=1).round(4)

    return out
