import math
import pytest
from travelmind_ml.metrics import precision_at_k, ndcg_at_k, online_metrics


def test_known_metrics():
    truth = {"a": 3, "b": 2, "c": 0}
    assert precision_at_k(["a", "c", "b"], truth, 5) == 0.4
    ideal = 7 + 3 / math.log2(3)
    assert ndcg_at_k(["c", "a", "b"], truth, 3) == pytest.approx((7 / math.log2(3) + 3 / 2) / ideal)
    assert ndcg_at_k(["a", "b", "c"], truth, 10) == 1


@pytest.mark.parametrize("fn", [precision_at_k, ndcg_at_k])
def test_unjudged_not_negative(fn):
    with pytest.raises(ValueError, match="Unjudged"):
        fn(["unknown"], {"a": 3}, 5)


def test_zero_relevance_and_empty():
    assert ndcg_at_k(["a"], {"a": 0}, 10) == 0
    assert precision_at_k([], {}, 5) == 0


def test_unique_event_metrics():
    common = {
        "anonymous_user_id": "usr_1",
        "trip_id": "trip_1",
        "recommendation_run_id": "rec_1",
        "poi_id": "poi_1",
        "itinerary_item_id": "item_1",
    }
    events = [
        dict(common, event_id=str(i), event_type=t)
        for i, t in enumerate(
            [
                "recommendation_impression",
                "recommendation_impression",
                "add_to_route",
                "add_to_route",
                "itinerary_item_created",
                "replace_item",
                "replace_item",
            ]
        )
    ]
    result = online_metrics(events + events)
    assert result["accepted_recommendation_rate"] == 1 and result["replacement_rate"] == 1
    assert online_metrics([])["replacement_rate"] is None
