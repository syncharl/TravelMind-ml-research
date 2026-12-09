from fastapi.testclient import TestClient

from travelmind_ml.moscow_ui.app import app
from travelmind_ml.moscow_v3 import ranking as rk


def test_examples_match_published_rankings_and_free_text_bypasses_model(monkeypatch):
    def unavailable(*args):
        raise OSError("model is offline")

    monkeypatch.setattr(rk, "load_model", unavailable)
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        meta = client.get("/api/catalog").json()
        assert meta["count"] == 453
        sample = meta["examples"][0]["query"]
        ranks = rk.read_json(rk.BASE / "data/rankings.json")["m3-8e71826869"]
        for method, ids in ranks.items():
            body = client.post("/api/search", json={"query": sample, "method": method}).json()
            assert body["origin"] == "snapshot"
            assert [p["id"] for p in body["items"]] == ids
        for method in ["BM25", "E0"]:
            body = client.post("/api/search", json={"query": "московский балет", "method": method}).json()
            assert body["origin"] == "live"
            assert len({p["id"] for p in body["items"]}) == 10
        assert (
            client.post("/api/search", json={"query": "мой новый запрос", "method": "E2"}).status_code == 503
        )
        response = client.post("/api/search", json={"query": "зхйфыъгг", "method": "BM25"})
        assert response.json()["items"] == []
        assert not client.get("/health").json()["semantic_index_ready"]
        for invalid in [{"query": " "}, {"query": "музыка", "method": "unknown"}, {"query": "ф" * 1201}]:
            assert client.post("/api/search", json=invalid).status_code == 422
