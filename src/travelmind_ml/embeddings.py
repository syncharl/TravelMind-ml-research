from __future__ import annotations

from typing import Protocol
import hashlib

import numpy as np


class Embedder(Protocol):
    dimension: int

    def encode_queries(self, texts: list[str]) -> np.ndarray: ...

    def encode_documents(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """E5 adapter. Prefixes are explicit because E5 was trained with query:/passage:."""

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        revision: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(
            model_name, revision=revision, local_files_only=local_files_only, device="cpu"
        )
        self.revision = revision or getattr(self.model[0].auto_model.config, "_commit_hash", None)
        if not self.revision:
            raise ValueError("Embedding model revision could not be resolved")
        probe = self.model.encode(["query: тест"], normalize_embeddings=True)
        self.dimension = int(probe.shape[1])

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        prepared = [f"query: {text}" for text in texts]
        return np.asarray(
            self.model.encode(prepared, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        prepared = [f"passage: {text}" for text in texts]
        return np.asarray(
            self.model.encode(prepared, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )


class DeterministicTestEmbedder:
    """Only for tests/smoke runs; never use as a production model."""

    def __init__(self, dimension: int = 32) -> None:
        self.dimension = dimension

    def _encode(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            vec = np.zeros(self.dimension, dtype=np.float32)
            for token in text.lower().split():
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest, "little") % self.dimension
                vec[idx] += 1.0
            norm = np.linalg.norm(vec)
            rows.append(vec / norm if norm else vec)
        return np.vstack(rows)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)


def prepare_artifact(pois_path, output_dir, embedder):
    from pathlib import Path
    from .artifacts import sha256, write_json
    from .data import load_pois
    from .text import poi_to_text

    pois = load_pois(pois_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    matrix = embedder.encode_documents([poi_to_text(p) for p in pois])
    np.save(output / "embeddings.npy", matrix, allow_pickle=False)
    write_json(output / "poi_ids.json", [p.poi_id for p in pois])
    revision = getattr(embedder, "revision", "test-only")
    manifest = {
        "dataset_sha256": sha256(pois_path),
        "embedding_model": getattr(embedder, "model_name", "test-only"),
        "embedding_model_version": revision,
        "dimension": int(matrix.shape[1]),
        "count": len(pois),
        "embeddings_sha256": sha256(output / "embeddings.npy"),
        "poi_ids_sha256": sha256(output / "poi_ids.json"),
        "profile_template_version": "v1",
        "poi_template_version": "v1",
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def load_artifact(pois_path, output_dir):
    import json
    from pathlib import Path
    from .artifacts import sha256
    from .data import load_pois

    output = Path(output_dir)
    meta = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    pois = load_pois(pois_path)
    if meta["dataset_sha256"] != sha256(pois_path):
        raise ValueError("Dataset/embedding hash mismatch")
    for filename, key in [("embeddings.npy", "embeddings_sha256"), ("poi_ids.json", "poi_ids_sha256")]:
        if sha256(output / filename) != meta[key]:
            raise ValueError("Corrupt embedding artifact")
    ids = json.loads((output / "poi_ids.json").read_text(encoding="utf-8"))
    if ids != [p.poi_id for p in pois]:
        raise ValueError("POI order mismatch")
    matrix = np.load(output / "embeddings.npy", allow_pickle=False)
    if matrix.shape != (len(pois), meta["dimension"]) or not np.isfinite(matrix).all():
        raise ValueError("Invalid embedding matrix")
    if not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-4):
        raise ValueError("Embeddings must be normalized")
    return pois, matrix, meta
