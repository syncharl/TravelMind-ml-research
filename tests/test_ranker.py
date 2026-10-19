import pytest


@pytest.mark.parametrize("variant", ["E0", "E1", "E2", "E3"])
def test_filters_and_determinism(runtime, profile, variant):
    ranker = runtime.ranker
    profile = profile.model_copy(update={"avoid_tags": ["музеи"]})
    first = ranker.recommend(profile, runtime.pois, 50, runtime.embeddings, variant)
    assert all(r.poi_id != runtime.pois[0].poi_id for r in first if runtime.pois[0].category == "museum")
    excluded = {p.poi_id for p in runtime.pois if p.category == "museum"}
    assert not excluded & {r.poi_id for r in first}
    assert first == ranker.recommend(profile, runtime.pois, 50, runtime.embeddings, variant)
    assert all(0 <= r.score <= 1 for r in first)
    assert all(r.breakdown.freshness == 0.5 for r in first)


def test_missing_coordinates_and_empty(runtime, profile):
    pois = [p.model_copy(update={"latitude": None}) for p in runtime.pois]
    assert runtime.ranker.recommend(profile, pois, 10, runtime.embeddings) == []


def test_unknown_budget_neutral(runtime, profile):
    result = runtime.ranker.recommend(profile, runtime.pois, 10, runtime.embeddings)
    assert all(r.breakdown.budget == 0.5 for r in result)
    assert not any("уровню бюджета" in reason for r in result for reason in r.reasons)
