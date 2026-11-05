"""Check the real cached E5 and API in-process; never load benchmark profiles or labels."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import uuid

from fastapi.testclient import TestClient

from travelmind_ml.artifacts import write_json
from travelmind_ml.service import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reports/api_smoke.json"))
    args = parser.parse_args()
    artifact_dir = Path("artifacts")
    artifact_dir.mkdir(exist_ok=True)
    database = artifact_dir / ("api-smoke-" + uuid.uuid4().hex + ".sqlite")
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "scope": "Real cached E5; in-process FastAPI smoke, not HTTP latency or hold-out evaluation",
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    with TestClient(create_app(events_path=database)) as client:
        health = client.get("/health")
        health.raise_for_status()
        response = client.post(
            "/v1/recommend",
            json={
                "profile": {
                    "city": "Москва",
                    "interests": ["музеи", "современное искусство"],
                    "avoid_tags": ["рынки"],
                    "budget_level": 2,
                    "pace": "balanced",
                    "free_text": "Интересует история города",
                },
                "top_k": 5,
            },
        )
        response.raise_for_status()
        data = response.json()
        if len(data["items"]) != 5:
            raise ValueError("Smoke catalog must provide five recommendations")
        item = data["items"][0]
        event = {
            "event_id": "api-smoke-event",
            "event_type": "add_to_route",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "anonymous_user_id": "usr_api_smoke",
            "trip_id": "api_smoke_trip",
            "recommendation_run_id": data["recommendation_run_id"],
            "poi_id": item["poi_id"],
            "rank": item["rank"],
            "model_version": data["model_version"],
        }
        for expected in ("created", "duplicate"):
            result = client.post("/v1/events", json=event)
            result.raise_for_status()
            if result.json()["status"] != expected:
                raise ValueError("Event persistence/idempotency failed")
        route = client.post(
            "/v1/route/optimize",
            json={
                "day_start_min": 600,
                "day_end_min": 780,
                "pois": [
                    {
                        "poi_id": item["poi_id"],
                        "utility": 0.9,
                        "visit_duration_min": 90,
                        "mandatory": True,
                        "open_minute": 600,
                        "close_minute": 780,
                    }
                ],
                "travel_time_matrix_min": [[0, 15], [15, 0]],
            },
        )
        route.raise_for_status()
        if route.json()["status"] != "feasible":
            raise ValueError("Expected a feasible smoke route")
        report.update(
            health=health.json(),
            recommendation_count=len(data["items"]),
            versions=data["versions"],
            event_persistence_and_idempotency="passed",
            route=route.json(),
        )
    write_json(args.out, report)
    print(f"Real E5/API smoke passed: {args.out}; isolated event database: {database}")


if __name__ == "__main__":
    main()
