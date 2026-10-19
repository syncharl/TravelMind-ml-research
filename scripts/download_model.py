"""Download the exact model revision recorded in the embedding artifact."""

import json
from pathlib import Path
from travelmind_ml.embeddings import SentenceTransformerEmbedder

if __name__ == "__main__":
    manifest = json.loads(Path("data/embeddings/manifest.json").read_text())
    model = SentenceTransformerEmbedder(manifest["embedding_model"], manifest["embedding_model_version"])
    print({"model": model.model_name, "revision": model.revision, "dimension": model.dimension})
