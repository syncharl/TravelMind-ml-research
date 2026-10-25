from fastapi.testclient import TestClient
import pytest
from travelmind_ml.service import create_app
from travelmind_ml.events import EventStore


def test_e2e_recommend_events_persistence(runtime, profile, tmp_path):
    db = tmp_path / "events.sqlite"
    calls = []

    def factory():
        calls.append(1)
        return runtime

    app = create_app(factory, db)
    with TestClient(app) as client:
        assert client.get("/health").json()["poi_count"] == 8
        response = client.post("/v1/recommend", json={"profile": profile.model_dump(), "top_k": 3})
        assert response.status_code == 200
        data = response.json()
        item = data["items"][0]
        assert item["rank"] == 1 and isinstance(item["score"], float)
        assert data["validation_status"] == runtime.ranker.config["validation_status"]
        event = dict(
            event_id="evt_1",
            event_type="add_to_route",
            timestamp="2026-09-17T12:00:00Z",
            anonymous_user_id="usr_123",
            trip_id="trip_1",
            recommendation_run_id=data["recommendation_run_id"],
            poi_id=item["poi_id"],
            rank=1,
            model_version=data["model_version"],
        )
        assert client.post("/v1/events", json=event).json()["status"] == "created"
        assert client.post("/v1/events", json=event).json()["status"] == "duplicate"
        assert client.post("/v1/events", json=dict(event, poi_id="different")).status_code == 409
        assert client.post("/v1/recommend", json={"profile": profile.model_dump()}).status_code == 200
    assert len(calls) == 1
    assert len(EventStore(db).events()) == 1
    with TestClient(create_app(factory, db)) as client:
        assert client.post("/v1/events", json=event).json()["status"] == "duplicate"


@pytest.mark.parametrize(
    "change",
    [
        {"interests": []},
        {"interests": [" "]},
        {"budget_level": -1},
        {"budget_level": 5},
        {"city": "Paris"},
        {"pace": "slow"},
    ],
)
def test_profile_validation(runtime, profile, tmp_path, change):
    with TestClient(create_app(lambda: runtime, tmp_path / "db")) as c:
        assert (
            c.post("/v1/recommend", json={"profile": dict(profile.model_dump(), **change)}).status_code == 422
        )


@pytest.mark.parametrize("top", [0, 51])
def test_top_k_validation(runtime, profile, tmp_path, top):
    with TestClient(create_app(lambda: runtime, tmp_path / "db")) as c:
        assert (
            c.post("/v1/recommend", json={"profile": profile.model_dump(), "top_k": top}).status_code == 422
        )


def test_all_filtered(runtime, profile, tmp_path):
    profile = profile.model_copy(update={"avoid_tags": list({p.category for p in runtime.pois})})
    with TestClient(create_app(lambda: runtime, tmp_path / "db")) as c:
        assert c.post("/v1/recommend", json={"profile": profile.model_dump()}).json()["items"] == []


def test_startup_failure_is_not_healthy(tmp_path):
    def fail():
        raise ValueError("bad artifacts")

    with pytest.raises(ValueError, match="bad artifacts"):
        with TestClient(create_app(fail, tmp_path / "db")):
            pass
