import argparse
from travelmind_ml.embeddings import SentenceTransformerEmbedder, prepare_artifact

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pois", default="data/final/pois.csv")
    p.add_argument("--out", default="data/embeddings")
    p.add_argument("--model", default="intfloat/multilingual-e5-small")
    p.add_argument("--revision")
    a = p.parse_args()
    print(prepare_artifact(a.pois, a.out, SentenceTransformerEmbedder(a.model, revision=a.revision)))
