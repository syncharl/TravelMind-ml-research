import math


def _validate(ranked_ids, relevance, k):
    if k <= 0:
        raise ValueError("k must be positive")
    if len(ranked_ids) != len(set(ranked_ids)):
        raise ValueError("Duplicate ranked IDs")
    if any(not math.isfinite(float(v)) or v not in (0, 1, 2, 3) for v in relevance.values()):
        raise ValueError("Invalid relevance")
    missing = set(ranked_ids[:k]) - set(relevance)
    if missing:
        raise ValueError("Unjudged results: " + ", ".join(sorted(missing)))


def precision_at_k(ranked_ids, relevance, k, threshold=2):
    _validate(ranked_ids, relevance, k)
    return sum(relevance[p] >= threshold for p in ranked_ids[:k]) / k


def ndcg_at_k(ranked_ids, relevance, k):
    _validate(ranked_ids, relevance, k)

    def dcg(grades):
        return sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate(grades))

    ideal = dcg(sorted(relevance.values(), reverse=True)[:k])
    return dcg([relevance[p] for p in ranked_ids[:k]]) / ideal if ideal else 0.0


def online_metrics(events):
    unique = {e["event_id"]: e for e in events}.values()

    def key(e):
        return (e["anonymous_user_id"], e["trip_id"], e["recommendation_run_id"], e["poi_id"])

    impressions = {key(e) for e in unique if e["event_type"] == "recommendation_impression"}
    accepted = {key(e) for e in unique if e["event_type"] == "add_to_route"}
    created = {
        (e["trip_id"], e["itinerary_item_id"]) for e in unique if e["event_type"] == "itinerary_item_created"
    }
    replaced = {(e["trip_id"], e["itinerary_item_id"]) for e in unique if e["event_type"] == "replace_item"}
    return {
        "accepted_recommendation_rate": len(accepted & impressions) / len(impressions)
        if impressions
        else None,
        "replacement_rate": len(replaced & created) / len(created) if created else None,
        "unmatched_acceptances": len(accepted - impressions),
        "unmatched_replacements": len(replaced - created),
    }
