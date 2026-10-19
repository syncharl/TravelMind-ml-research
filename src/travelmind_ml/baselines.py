"""All four variants share filters and deterministic tie breaking."""


def rank_variant(ranker, variant, profile, pois, embeddings, top_k=10):
    return [r.poi_id for r in ranker.recommend(profile, pois, top_k, embeddings, variant)]
