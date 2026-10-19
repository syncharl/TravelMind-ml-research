from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import requests

from .config import AppConfig


def _chunks(items: list[str], size: int) -> Iterable[list[str]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _first_claim_value(entity: dict[str, Any], prop: str) -> Any:
    claims = entity.get("claims", {}).get(prop, [])
    if not claims:
        return None

    # Prefer preferred rank, then normal rank; ignore deprecated where possible.
    claims = sorted(
        claims,
        key=lambda c: {"preferred": 0, "normal": 1, "deprecated": 2}.get(c.get("rank"), 3),
    )
    for claim in claims:
        snak = claim.get("mainsnak", {})
        value = snak.get("datavalue")
        if value is not None:
            return value.get("value")
    return None


def _entity_id_from_claim(entity: dict[str, Any], prop: str) -> str | None:
    value = _first_claim_value(entity, prop)
    if isinstance(value, dict):
        return value.get("id")
    return None


def _text_in(entity: dict[str, Any], field: str, languages=("ru", "en")) -> str | None:
    values = entity.get(field, {})
    for lang in languages:
        if lang in values:
            return values[lang].get("value")
    return None


def parse_entity(qid: str, entity: dict[str, Any]) -> dict[str, Any]:
    sitelinks = entity.get("sitelinks", {})
    ruwiki = sitelinks.get("ruwiki", {})
    enwiki = sitelinks.get("enwiki", {})

    return {
        "wikidata_id": qid,
        "wikidata_label": _text_in(entity, "labels"),
        "wikidata_description": _text_in(entity, "descriptions"),
        "wikidata_website": _first_claim_value(entity, "P856"),
        "wikidata_image": _first_claim_value(entity, "P18"),
        "wikidata_commons_category": _first_claim_value(entity, "P373"),
        "wikidata_instance_of": _entity_id_from_claim(entity, "P31"),
        "wikipedia_ru_title": ruwiki.get("title"),
        "wikipedia_en_title": enwiki.get("title"),
        "wikidata_sitelinks": len(sitelinks),
        "wikidata_lastrevid": entity.get("lastrevid"),
    }


def fetch_entities(
    qids: list[str],
    config: AppConfig,
    *,
    batch_size: int = 50,
    pause_seconds: float = 0.1,
    max_attempts: int = 5,
) -> pd.DataFrame:
    unique_qids = sorted({q for q in qids if isinstance(q, str) and q.startswith("Q")})
    if not unique_qids:
        return pd.DataFrame(columns=["wikidata_id"])

    session = requests.Session()
    session.headers.update({"User-Agent": config.user_agent, "Accept": "application/json"})

    rows: list[dict[str, Any]] = []

    for batch in _chunks(unique_qids, batch_size):
        params = {
            "action": "wbgetentities",
            "ids": "|".join(batch),
            "languages": "ru|en",
            "languagefallback": "1",
            "props": "labels|descriptions|claims|sitelinks",
            "format": "json",
            "formatversion": "2",
            "origin": "*",
        }

        payload: dict[str, Any] | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                response = session.get(config.wikidata_api_url, params=params, timeout=60)
                if response.status_code in {429, 503}:
                    time.sleep(min(30, 2**attempt))
                    continue
                response.raise_for_status()
                payload = response.json()
                break
            except requests.RequestException:
                if attempt == max_attempts:
                    raise
                time.sleep(min(30, 2**attempt))

        if payload is None:
            continue

        entities = payload.get("entities", {})
        if isinstance(entities, list):
            # formatversion=2 may return a list depending on MediaWiki version.
            iterator = ((e.get("id"), e) for e in entities)
        else:
            iterator = entities.items()

        for qid, entity in iterator:
            if not qid or not isinstance(entity, dict) or entity.get("missing") is not None:
                continue
            rows.append(parse_entity(qid, entity))

        time.sleep(pause_seconds)

    return pd.DataFrame(rows)


def enrich_with_wikidata(df: pd.DataFrame, config: AppConfig) -> pd.DataFrame:
    if df.empty or "wikidata_id" not in df.columns:
        return df.copy()

    qids = df["wikidata_id"].dropna().astype(str).tolist()
    enrichment = fetch_entities(qids, config)
    if enrichment.empty:
        return df.copy()

    return df.merge(enrichment, on="wikidata_id", how="left", validate="m:1")


def save_wikidata_enrichment(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
