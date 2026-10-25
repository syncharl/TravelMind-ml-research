import numpy as np
import pytest


@pytest.mark.parametrize("variant", ["E0", "E1"])
def test_rules_need_neither_embedder_nor_embeddings(runtime, profile, variant):
    class ForbiddenEmbedder:
        def encode_queries(self, texts):
            raise AssertionError("A non-semantic baseline must not encode queries")

    class ForbiddenEmbeddings:
        def __getattribute__(self, name):
            raise AssertionError("A non-semantic baseline must not inspect embeddings")

    ranker = runtime.ranker
    ranker.embedder = ForbiddenEmbedder()
    expected = ranker.recommend(profile, runtime.pois, variant=variant)
    assert expected
    assert all(result.breakdown.semantic == 0 for result in expected)
    assert expected == ranker.recommend(
        profile, runtime.pois, poi_embeddings=ForbiddenEmbeddings(), variant=variant
    )
    for result in expected:
        features = result.breakdown.model_dump()
        score = (
            features["popularity"]
            if variant == "E0"
            else sum(ranker.rules_weights[name] * features[name] for name in ranker.rules_weights)
        )
        assert result.score == pytest.approx(score)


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
