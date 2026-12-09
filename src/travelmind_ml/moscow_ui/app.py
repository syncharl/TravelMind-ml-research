import logging
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Literal
from urllib.parse import urlencode

import httpx
import numpy as np
from huggingface_hub.errors import HfHubHTTPError
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from travelmind_ml.moscow_v3 import ranking as rk

STATIC = Path(__file__).with_name("static")
EXAMPLES = {
    "m3-8e71826869": "Парк у воды",
    "m3-14329e54c9": "Литературная Москва",
    "m3-b750e7bb79": "Классическая музыка",
}
Method = Literal["E0", "BM25", "E2", "E2_QE", "E2_MMR", "RRF"]
logger = logging.getLogger(__name__)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1200)
    method: Method = "E2"

    @field_validator("query")
    @classmethod
    def clean_query(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("Требуется текст запроса")
        return value


class Catalog:
    def __init__(self):
        self.places, profiles = rk.data()
        self.taxonomy = rk.read_json(rk.BASE / "taxonomy.json")
        self.config = rk.read_json(rk.BASE / "protocol.json")
        self.concepts = rk.read_json(rk.BASE / "concepts.json")
        self.ids, self.docs = rk.catalog_texts(self.places, self.taxonomy)
        self.popular = sorted(self.ids, key=lambda p: -int(self.places[p]["views_month"]))[
            : self.config["top_k"]
        ]
        self.examples = [{"label": label, "query": profiles[q]["query"]} for q, label in EXAMPLES.items()]
        frozen = rk.read_json(rk.BASE / "data/rankings.json")
        additions = rk.read_json(rk.BASE / "data/expansions.json")
        self.examples_by_text = {profiles[q]["query"]: (frozen[q], additions[q]) for q in EXAMPLES}
        self.index = None
        self.lock = Lock()
        self.semantic = lru_cache(maxsize=32)(self._semantic)

    def _semantic(self, query):
        with self.lock:
            if self.index is None:
                model = rk.load_model(self.config, os.environ.get("TRAVELMIND_MODEL_PATH"))
                self.index = rk.SearchIndex(self.places, self.taxonomy, self.concepts, model)
            ranks, additions = self.index.search({"input": {"query": query}}, self.config)
            return ranks["input"], additions["input"]

    def search(self, query, method):
        if query in self.examples_by_text:
            runs, terms = self.examples_by_text[query]
            return runs[method], terms if method == "E2_QE" else [], "snapshot"
        if method == "E0":
            return self.popular, [], "live"
        if method == "BM25":
            scores = rk.bm25(self.docs, [query], self.config["bm25_k1"], self.config["bm25_b"])[0]
            if not np.any(scores):
                return [], [], "live"
            order = np.argsort(-scores, kind="stable")[: self.config["top_k"]]
            return [self.ids[i] for i in order], [], "live"
        try:
            runs, terms = self.semantic(query)
        except (OSError, RuntimeError, ValueError, HfHubHTTPError, httpx.TransportError) as exc:
            logger.warning("Semantic search unavailable: %s", exc)
            raise HTTPException(
                503, "Модель E5 недоступна. Сейчас доступны примеры, BM25 и популярность."
            ) from exc
        return runs[method], terms if method == "E2_QE" else [], "live"

    def card(self, pid):
        p = self.places[pid]
        return {
            "id": pid,
            "name": p["name"],
            "category": self.taxonomy[p["category"]]["ru"],
            "summary": p["article_intro"],
            "address": p["address"],
            "source": p["article_url"],
            "map": "https://www.openstreetmap.org/?"
            + urlencode({"mlat": p["latitude"], "mlon": p["longitude"]}),
        }


@asynccontextmanager
async def lifespan(app):
    app.state.catalog = Catalog()
    yield


app = FastAPI(title="TravelMind · Москва", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health(request: Request):
    catalog = request.app.state.catalog
    return {"status": "ok", "places": len(catalog.places), "semantic_index_ready": catalog.index is not None}


@app.get("/api/catalog")
def catalog_info(request: Request):
    catalog = request.app.state.catalog
    return {"count": len(catalog.places), "examples": catalog.examples, "methods": catalog.config["variants"]}


@app.post("/api/search")
def search(payload: SearchRequest, request: Request):
    catalog = request.app.state.catalog
    ids, terms, source = catalog.search(payload.query, payload.method)
    return {
        "method": payload.method,
        "origin": source,
        "expansion": terms,
        "items": [catalog.card(p) for p in ids],
    }
