"""Fixed retrieval treatments. Relevance judgements never enter this module."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

from travelmind_ml.embeddings import SentenceTransformerEmbedder

BASE = Path(__file__).resolve().parents[3] / "experiments" / "moscow_v3"


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, fields, rows, *, excel=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig" if excel else "utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def release_fingerprint(digest=None):
    if digest is None:
        digest = sha(BASE / "manifest.json")
    return read_json(BASE / "compatible_releases.json").get(digest, digest)


def data():
    pois = {r["poi_id"]: r for r in read_rows(BASE / "data/places.csv") if r["cohort"] == "benchmark"}
    profiles = {r["profile_id"]: r for r in read_rows(BASE / "data/profiles.csv")}
    return pois, profiles


def text(s):
    return unicodedata.normalize("NFC", s.lower()).replace("ё", "е")


def tokens(s):
    return re.findall(r"[а-яa-z0-9]+", text(s))


def concepts_for(query, concepts, limit, similarities):
    parts = re.split(r"[,;.!?]|\b(?:но|однако|а)\b", text(query))
    positive = " ".join(p for p in parts if not re.search(r"\b(?:не|без|кроме|исключая|избегаю)\b", p))
    candidates = []
    for i, (_, anchors, _) in enumerate(concepts):
        hits = sum(bool(re.search(r"\b" + re.escape(text(anchor)), positive)) for anchor in anchors)
        if hits:
            candidates.append((-hits, -float(similarities[i]), i))
    return [i for _, _, i in sorted(candidates)[:limit]]


def bm25(docs, queries, k1, b):
    bag = [Counter(tokens(s)) for s in docs]
    lengths = np.array([sum(c.values()) for c in bag])
    avg = max(1.0, float(lengths.mean()))
    norm = k1 * (1 - b + b * lengths / avg)
    index = {}
    for i, counts in enumerate(bag):
        for word, freq in counts.items():
            index.setdefault(word, []).append((i, freq))
    result = np.zeros((len(queries), len(docs)))
    for i, q in enumerate(queries):
        for word in set(tokens(q)):
            matches = index.get(word, [])
            if matches:
                idx, freq = np.array(matches).T
                idf = np.log1p((len(bag) - len(idx) + 0.5) / (len(idx) + 0.5))
                result[i, idx] += idf * freq * (k1 + 1) / (freq + norm[idx])
    return result


def mmr(order, scores, vectors, cats, cfg):
    candidates = order[: cfg["mmr_pool"]]
    rel = scores[candidates]
    rel = (rel - rel.min()) / max(float(np.ptp(rel)), 1e-12)
    sub = vectors[candidates]
    sem = np.clip(sub @ sub.T, 0, 1)
    groups = cats[candidates]
    weight = cfg["mmr_category_weight"]
    similarity = weight * (groups[:, None] == groups[None, :]) + (1 - weight) * sem
    used = np.zeros(len(candidates), dtype=bool)
    redundancy = np.zeros(len(candidates))
    result = []
    for _ in range(min(cfg["top_k"], len(candidates))):
        merit = cfg["mmr_lambda"] * rel - (1 - cfg["mmr_lambda"]) * redundancy
        merit[used] = -np.inf
        pick = int(np.argmax(merit))
        result.append(candidates[pick])
        used[pick] = True
        redundancy = np.maximum(redundancy, similarity[:, pick])
    return result


def catalog_texts(pois, taxonomy):
    ids = sorted(pois)
    docs = [
        ". ".join(
            s
            for s in (
                pois[p]["name"],
                taxonomy[pois[p]["category"]]["ru"],
                pois[p]["description"],
                pois[p]["article_intro"][:550],
                pois[p]["guide_note"][:220],
            )
            if s
        )
        for p in ids
    ]
    return ids, docs


class SearchIndex:
    def __init__(self, pois, taxonomy, concepts, embedder):
        self.ids, self.docs = catalog_texts(pois, taxonomy)
        self.cats = np.array([pois[p]["category"] for p in self.ids])
        self.popularity = np.argsort(
            -np.array([int(pois[p]["views_month"]) for p in self.ids]), kind="stable"
        )
        self.embedder = embedder
        self.concepts = concepts
        self.matrix = embedder.encode_documents(self.docs)
        self.concept_matrix = embedder.encode_documents([c[0] + ". " + c[2] for c in concepts])

    def search(self, profiles, cfg):
        keys = sorted(profiles)
        queries = [profiles[q]["query"] for q in keys]
        plain = self.embedder.encode_queries(queries)
        std = plain @ self.matrix.T
        nearest = plain @ self.concept_matrix.T
        choices = [
            concepts_for(s, self.concepts, cfg["qe_max_concepts"], row)
            for s, row in zip(queries, nearest, strict=True)
        ]
        expansions = {q: [self.concepts[j][2] for j in c] for q, c in zip(keys, choices, strict=True)}
        expanded = plain.copy()
        changed = [i for i, q in enumerate(keys) if expansions[q]]
        if changed:
            expanded[changed] = self.embedder.encode_queries(
                [queries[i] + ". " + ". ".join(expansions[keys[i]]) for i in changed]
            )
        enhanced = expanded @ self.matrix.T
        lex = bm25(self.docs, queries, cfg["bm25_k1"], cfg["bm25_b"])

        def order(scores):
            return np.argsort(-scores, kind="stable")

        runs = {}
        for i, q in enumerate(keys):
            sem, literal = order(std[i]), order(lex[i])
            fusion = 1 / (cfg["rrf_k"] + 1 + np.argsort(sem)) + 1 / (cfg["rrf_k"] + 1 + np.argsort(literal))
            variants = {
                "E0": self.popularity,
                "E2": sem,
                "E2_QE": order(enhanced[i]),
                "E2_MMR": mmr(sem, std[i], self.matrix, self.cats, cfg),
                "BM25": literal,
                "RRF": order(fusion),
            }
            runs[q] = {k: [self.ids[j] for j in v[: cfg["top_k"]]] for k, v in variants.items()}
        return runs, expansions


def compute(pois, profiles, cfg, concepts, taxonomy, embedder):
    return SearchIndex(pois, taxonomy, concepts, embedder).search(profiles, cfg)


def load_model(cfg, model_path=None):
    from huggingface_hub import snapshot_download
    import torch

    torch.set_num_threads(min(4, torch.get_num_threads()))
    if model_path:
        # A local copy must contain the same model/tokenizer bytes as the published run.
        folder = Path(model_path)
    else:
        folder = Path(
            snapshot_download(
                cfg["model"],
                revision=cfg["revision"],
                allow_patterns=list(read_json(BASE / "model_files.json")),
            )
        )
    for file, digest in read_json(BASE / "model_files.json").items():
        if sha(folder / file) != digest:
            raise ValueError(f"Unexpected model file: {file}")
    return SentenceTransformerEmbedder(str(folder), cfg["revision"], local_files_only=True)


def build_rankings(output, model_path=None):
    cfg = read_json(BASE / "protocol.json")
    model = load_model(cfg, model_path)
    places, profiles = data()
    profiles.update({r["profile_id"]: r for r in read_rows(BASE / "data/study_tasks.csv")})
    results, extra = compute(
        places, profiles, cfg, read_json(BASE / "concepts.json"), read_json(BASE / "taxonomy.json"), model
    )
    dump(output / "rankings.json", results)
    dump(output / "expansions.json", extra)
