import hashlib
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, HTTPException, Request
from .artifacts import sha256
from .embeddings import SentenceTransformerEmbedder, load_artifact
from .events import EventStore
from .optimizer import optimize_single_day
from .ranker import ContentContextRanker
from .schemas import Event, RecommendRequest, RecommendResponse, RouteRequest

logger = logging.getLogger("travelmind")


@dataclass
class Runtime:
    pois: list
    ranker: ContentContextRanker
    embeddings: object
    versions: dict


def load_runtime():
    path = os.getenv("POI_PATH", "data/final/pois.csv")
    pois, embeddings, meta = load_artifact(path, os.getenv("EMBEDDINGS_DIR", "data/embeddings"))
    if meta["embedding_model"] == "test-only":
        raise ValueError("Test embeddings are forbidden in serving")
    embedder = SentenceTransformerEmbedder(
        meta["embedding_model"], revision=meta["embedding_model_version"], local_files_only=True
    )
    config_path = os.getenv("RANKER_CONFIG", "configs/ranker.yaml")
    taxonomy_path = os.getenv("TAXONOMY_CONFIG", "configs/taxonomy.yaml")
    ranker = ContentContextRanker(embedder, config_path, taxonomy_path)
    if (
        meta["embedding_model"] != ranker.config["embedding_model"]
        or meta["poi_template_version"] != "v1"
        or meta["profile_template_version"] != ranker.config["profile_template_version"]
        or meta["dimension"] != embedder.dimension
    ):
        raise ValueError("Incompatible model/template artifact")
    versions = {
        k: ranker.config[k]
        for k in ["ranker_version", "feature_version", "weights_version", "profile_template_version"]
    }
    versions.update(
        dataset_version="moscow-" + meta["dataset_sha256"][:16],
        embedding_model_version=meta["embedding_model_version"],
        ranker_config_sha256=sha256(config_path),
        taxonomy_sha256=sha256(taxonomy_path),
    )
    return Runtime(pois, ranker, embeddings, versions)


def create_app(runtime_factory=load_runtime, events_path=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.runtime = runtime_factory()
        app.state.store = EventStore(events_path or os.getenv("EVENTS_DB", "data/events/events.sqlite"))
        yield

    app = FastAPI(title="TravelMind ML prototype", version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def request_logging(request: Request, call_next):
        request.state.request_id = uuid.uuid4().hex
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.error("request_id=%s path=%s errors=unhandled", request.state.request_id, request.url.path)
            raise
        response.headers["X-Request-ID"] = request.state.request_id
        logger.info(
            "request_id=%s path=%s latency_ms=%.3f errors=%s",
            request.state.request_id,
            request.url.path,
            (time.perf_counter() - started) * 1000,
            response.status_code if response.status_code >= 400 else "",
        )
        return response

    @app.get("/health")
    def health():
        rt = app.state.runtime
        return {
            "status": "ok",
            "model_loaded": True,
            "poi_count": len(rt.pois),
            "model_version": rt.ranker.config["ranker_version"],
            "validation_status": rt.ranker.config["validation_status"],
        }

    @app.post("/v1/recommend", response_model=RecommendResponse)
    def recommend(payload: RecommendRequest, request: Request):
        rt = app.state.runtime
        if payload.profile.city.casefold() != "москва":
            raise HTTPException(422, "MVP поддерживает только Москву")
        items = rt.ranker.recommend(payload.profile, rt.pois, payload.top_k, rt.embeddings)
        response = RecommendResponse(
            recommendation_run_id="rec_" + uuid.uuid4().hex,
            model_version=rt.ranker.config["ranker_version"],
            validation_status=rt.ranker.config["validation_status"],
            versions=rt.versions,
            items=items,
        )
        app.state.store.save_run(
            response, hashlib.sha256(payload.profile.model_dump_json().encode()).hexdigest()
        )
        logger.info(
            "request_id=%s recommendation_run_id=%s model_version=%s candidate_count=%s returned_count=%s",
            request.state.request_id,
            response.recommendation_run_id,
            response.model_version,
            sum(rt.ranker.eligible(payload.profile, p) for p in rt.pois),
            len(items),
        )
        return response

    @app.post("/v1/events")
    def event(payload: Event):
        try:
            created = app.state.store.add(payload)
        except ValueError as e:
            raise HTTPException(409, str(e)) from e
        return {"event_id": payload.event_id, "status": "created" if created else "duplicate"}

    @app.post("/v1/route/optimize")
    def route(payload: RouteRequest):
        return optimize_single_day(payload)

    return app


app = create_app()
