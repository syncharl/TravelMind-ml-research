import numpy as np


def test_popularity_not_rating(runtime, profile):
    pois = [
        p.model_copy(update={"rating": 5.0 if i else 0.0, "popularity_proxy": 1.0 if i == 0 else 0.0})
        for i, p in enumerate(runtime.pois)
    ]
    result = runtime.ranker.recommend(profile, pois, 10, runtime.embeddings, "E0")
    assert result[0].poi_id == pois[0].poi_id


def test_order_independent_ties(runtime, profile):
    a = runtime.ranker.recommend(profile, runtime.pois, 50, runtime.embeddings, "E0")
    b = runtime.ranker.recommend(
        profile, list(reversed(runtime.pois)), 50, np.flip(runtime.embeddings, axis=0), "E0"
    )
    assert [x.poi_id for x in a] == [x.poi_id for x in b]
