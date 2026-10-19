import json
import pandas as pd
import pytest
from travelmind_ml.artifacts import sha256
from travelmind_ml.ingestion.config import DedupConfig, load_config
from travelmind_ml.ingestion.deduplicate import deduplicate_pois
from travelmind_ml.ingestion.normalize import normalize_name, normalize_pois
from travelmind_ml.ingestion.osm import transform_osm
from travelmind_ml.ingestion.pipeline import run_pipeline
from travelmind_ml.ingestion.quality import build_quality_report
from travelmind_ml.ingestion.wikidata import parse_entity


def test_name_normalization():
    assert normalize_name("  Ёлка—Музей！  ") == "елка музей"


def test_parser_centers_and_wikidata_fallback():
    payload = {
        "_fetched_at": "fixed",
        "elements": [
            {
                "type": "way",
                "id": 1,
                "center": {"lat": 55.7, "lon": 37.6},
                "tags": {"wikidata": "Q1", "tourism": "museum"},
            }
        ],
    }
    frame = transform_osm(payload, "Москва")
    assert frame.iloc[0].latitude == 55.7 and frame.iloc[0].category_osm == "museum"
    frame["wikidata_label"] = "Музей из Wikidata"
    norm = normalize_pois(frame, load_config("configs/pois_moscow.yaml"))
    assert norm.iloc[0]["name"] == "Музей из Wikidata"
    assert pd.isna(norm.iloc[0].rating)


def test_wikidata_parse():
    row = parse_entity(
        "Q1",
        {
            "labels": {"en": {"value": "Museum"}},
            "lastrevid": 123,
            "sitelinks": {"ruwiki": {"title": "Музей"}},
            "claims": {"P856": [{"mainsnak": {"datavalue": {"value": "https://example.org"}}}]},
        },
    )
    assert (
        row["wikidata_label"] == "Museum"
        and row["wikidata_lastrevid"] == 123
        and row["wikidata_sitelinks"] == 1
    )


@pytest.mark.parametrize(
    "name2,distance,qids,reason",
    [
        ("Другое", 1.0, ["Q1", "Q1"], "same_wikidata_id"),
        ("Ёлка музей", 0.0005, [None, None], "exact_name_nearby"),
        ("Елка музей!", 0.0001, [None, None], "exact_name_nearby"),
        ("Елка музей Москвы", 0.0001, [None, None], "fuzzy_name_nearby"),
    ],
)
def test_dedup_rules(name2, distance, qids, reason):
    frame = pd.DataFrame(
        [
            dict(
                source_record_id=f"osm:node:{i}",
                name=name,
                normalized_name=normalize_name(name),
                latitude=55.7 + i * distance,
                longitude=37.6,
                category="museum",
                wikidata_id=qids[i],
                completeness_score=0.5,
            )
            for i, name in enumerate(["Елка музей", name2])
        ]
    )
    final, audit = deduplicate_pois(
        frame, DedupConfig(fuzzy_name_threshold=85 if reason == "fuzzy_name_nearby" else 95)
    )
    assert len(final) == 1 and reason in set(audit.reason)
    reordered, _ = deduplicate_pois(
        frame.iloc[::-1], DedupConfig(fuzzy_name_threshold=85 if reason == "fuzzy_name_nearby" else 95)
    )
    assert final.poi_id.tolist() == reordered.poi_id.tolist()
    assert json.loads(final.iloc[0].source_record_ids) == ["osm:node:0", "osm:node:1"]


def test_offline_rebuild_no_http(catalog, monkeypatch):
    config, reportdir = catalog
    import requests

    def forbidden(*a, **k):
        raise AssertionError("HTTP forbidden")

    monkeypatch.setattr(requests.sessions.Session, "request", forbidden)
    first = sha256(config.output_root / "final/pois.csv")
    run_pipeline(config, offline=True, min_pois=1, min_categories=1, report_dir=reportdir)
    assert sha256(config.output_root / "final/pois.csv") == first
    (config.output_root / "raw/wikidata.json").unlink()
    with pytest.raises(FileNotFoundError):
        run_pipeline(config, offline=True, min_pois=1, min_categories=1, report_dir=reportdir)


@pytest.mark.parametrize(
    "column,value,gate",
    [
        ("name", " ", "name_present"),
        ("latitude", 999, "coordinate_ranges_valid"),
        ("category", "bogus", "category_valid"),
        ("popularity_proxy", 2, "popularity_proxy_range"),
    ],
)
def test_quality_gates(catalog, column, value, gate):
    config, _ = catalog
    frame = pd.read_csv(config.output_root / "final/pois.csv")
    frame.loc[0, column] = value
    report = build_quality_report(frame, frame, pd.DataFrame(), config.quality, min_pois=1, min_categories=1)
    assert not report["passed"] and not report["gates"][gate]


def test_empty_catalog_fails(catalog):
    config, _ = catalog
    frame = pd.read_csv(config.output_root / "final/pois.csv").iloc[:0]
    assert not build_quality_report(frame, frame, pd.DataFrame(), config.quality)["passed"]


def test_small_catalog_not_mvp(catalog):
    config, _ = catalog
    frame = pd.read_csv(config.output_root / "final/pois.csv")
    assert not build_quality_report(frame, frame, pd.DataFrame(), config.quality)["gates"]["minimum_pois"]


def test_outside_center_quarantined(catalog):
    config, reportdir = catalog
    from travelmind_ml.artifacts import write_json

    path = config.output_root / "raw/osm_moscow.json"
    payload = json.loads(path.read_text())
    payload["elements"].append(
        {
            "type": "way",
            "id": 99,
            "center": {"lat": 56.79, "lon": 51.58},
            "tags": {"name": "Протяжённый объект", "historic": "road"},
        }
    )
    write_json(path, payload)
    run_pipeline(config, offline=True, min_pois=1, min_categories=1, report_dir=reportdir)
    final = pd.read_csv(config.output_root / "final/pois.csv")
    assert "Протяжённый объект" not in final.name.tolist()
    report = json.loads((reportdir / "quality_report.json").read_text())
    assert report["quarantined_outside_bbox"] == 1 and report["passed"]


def test_default_fuzzy_threshold():
    frame = pd.DataFrame(
        [
            dict(
                source_record_id=f"osm:node:{i}",
                name=name,
                normalized_name=normalize_name(name),
                latitude=55.7,
                longitude=37.6,
                category="history",
                wikidata_id=None,
                completeness_score=0.5,
            )
            for i, name in enumerate(["Малый Гротесковый мост", "Малый гротесковый мостик"])
        ]
    )
    final, audit = deduplicate_pois(frame, DedupConfig())
    assert len(final) == 1 and audit.iloc[0].reason == "fuzzy_name_nearby"
