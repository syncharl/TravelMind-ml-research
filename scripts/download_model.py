"""Download the exact model revision recorded in the embedding artifact."""

import argparse
import json
from pathlib import Path
from travelmind_ml.embeddings import SentenceTransformerEmbedder

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/embeddings/manifest.json"))
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    model = SentenceTransformerEmbedder(manifest["embedding_model"], manifest["embedding_model_version"])
    print({"model": model.model_name, "revision": model.revision, "dimension": model.dimension})
