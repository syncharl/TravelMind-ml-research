from dataclasses import replace
import pytest

from travelmind_ml.artifacts import write_json
from travelmind_ml.ingestion.config import load_config
from travelmind_ml.ingestion.pipeline import run_pipeline
from travelmind_ml.embeddings import DeterministicTestEmbedder, prepare_artifact, load_artifact
from travelmind_ml.ranker import ContentContextRanker
from travelmind_ml.schemas import TripProfile
from travelmind_ml.service import Runtime


@pytest.fixture
def profile():
    return TripProfile(city="Москва", interests=["музеи"], budget_level=0, free_text="История")


@pytest.fixture
def catalog(tmp_path):
    config = replace(load_config("configs/pois_moscow.yaml"), output_root=tmp_path / "data")
    raw = config.output_root / "raw"
    raw.mkdir(parents=True)
    tags = [
        {"tourism": "museum"},
        {"tourism": "gallery"},
        {"tourism": "attraction"},
        {"tourism": "viewpoint"},
        {"leisure": "park"},
        {"historic": "memorial"},
        {"amenity": "theatre"},
        {"amenity": "marketplace"},
    ]
    elements = [
        {
            "type": "node",
            "id": i + 1,
            "lat": 55.72 + i * 0.01,
            "lon": 37.61,
            "version": 1,
            "tags": dict(t, name=f"Тест {i}", wikidata=f"Q{i + 1}"),
        }
        for i, t in enumerate(tags)
    ]
    write_json(raw / "osm_moscow.json", {"_fetched_at": "2026-01-01T00:00:00Z", "elements": elements})
    write_json(
        raw / "wikidata.json",
        {
            "fetched_at": "2026-01-01T00:00:00Z",
            "requested_ids": [f"Q{i + 1}" for i in range(8)],
            "entities": {
                f"Q{i + 1}": {
                    "id": f"Q{i + 1}",
                    "labels": {"ru": {"value": f"Место {i}"}},
                    "descriptions": {"ru": {"value": "Описание места"}},
                    "sitelinks": {},
                    "lastrevid": 42,
                }
                for i in range(8)
            },
        },
    )
    run_pipeline(config, offline=True, min_pois=1, min_categories=1, report_dir=tmp_path / "reports")
    return config, tmp_path / "reports"


@pytest.fixture
def runtime(catalog, tmp_path):
    config, _ = catalog
    path = config.output_root / "final/pois.csv"
    embedder = DeterministicTestEmbedder()
    prepare_artifact(path, tmp_path / "embeddings", embedder)
    pois, matrix, meta = load_artifact(path, tmp_path / "embeddings")
    return Runtime(pois, ContentContextRanker(embedder), matrix, {"dataset_version": meta["dataset_sha256"]})
