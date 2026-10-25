from pathlib import Path
import numpy as np
import yaml
from .schemas import Recommendation, ScoreBreakdown
from .text import normalize_tokens, profile_to_text


class ContentContextRanker:
    def __init__(self, embedder, config_path="configs/ranker.yaml", taxonomy_path="configs/taxonomy.yaml"):
        self.embedder = embedder
        self.config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        self.taxonomy = yaml.safe_load(Path(taxonomy_path).read_text(encoding="utf-8"))
        self.weights = self.config["weights"]
        self.rules_weights = self.config["rules_weights"]
        if self.config["active_model"] not in {"E0", "E1", "E2", "E3"}:
            raise ValueError("Unknown active ranker")
        if (
            set(self.rules_weights) != {"category", "budget", "freshness"}
            or not all(np.isfinite(v) and v >= 0 for v in self.rules_weights.values())
            or not np.isclose(sum(self.rules_weights.values()), 1)
        ):
            raise ValueError("Invalid rules weights")
        if (
            set(self.weights) != {"semantic", "category", "budget", "popularity", "freshness"}
            or not all(np.isfinite(v) and v >= 0 for v in self.weights.values())
            or not np.isclose(sum(self.weights.values()), 1)
        ):
            raise ValueError("Invalid weights")
        self.aliases = {
            a: cat
            for cat, aliases in self.taxonomy["aliases"].items()
            for a in normalize_tokens([cat] + aliases)
        }

    def tokens(self, values):
        tokens = set(normalize_tokens(values))
        return tokens | {self.aliases[t] for t in tokens if t in self.aliases}

    def eligible(self, profile, poi):
        return (
            profile.city.casefold() == poi.city.casefold()
            and poi.latitude is not None
            and poi.longitude is not None
            and not (self.tokens(profile.avoid_tags) & self.tokens([poi.category] + poi.tags))
        )

    def features(self, profile, pois, embeddings=None, *, include_semantic=True):
        """Use semantic=0 as an uncomputed sentinel for the E0/E1 breakdown."""
        if include_semantic:
            if embeddings is None:
                raise ValueError("Precomputed embeddings required")
            if embeddings.shape[0] != len(pois):
                raise ValueError("Embeddings not aligned")
        indices = [i for i, p in enumerate(pois) if self.eligible(profile, p)]
        if not indices:
            return []
        if include_semantic:
            query = self.embedder.encode_queries([profile_to_text(profile)])[0]
            semantic = np.clip((embeddings[indices] @ query + 1) / 2, 0, 1)
        else:
            semantic = np.zeros(len(indices))
        result = []
        for i, s in zip(indices, semantic, strict=True):
            p = pois[i]
            pt = self.tokens([p.category] + p.tags)
            category = sum(bool(self.tokens([interest]) & pt) for interest in profile.interests) / len(
                profile.interests
            )
            budget = (
                0.5
                if p.price_level is None
                else (
                    1.0
                    if p.price_level <= profile.budget_level
                    else max(0.0, 1 - (p.price_level - profile.budget_level) / 4)
                )
            )
            result.append(
                (
                    p,
                    dict(
                        semantic=float(s),
                        category=category,
                        budget=budget,
                        popularity=p.popularity_proxy,
                        freshness=p.freshness_score if p.freshness_score is not None else 0.5,
                    ),
                )
            )
        return result

    def recommend(self, profile, pois, top_k=10, poi_embeddings=None, variant=None):
        variant = variant or self.config["active_model"]
        if variant not in {"E0", "E1", "E2", "E3"}:
            raise ValueError("Unknown ranker")
        result = []
        for p, f in self.features(profile, pois, poi_embeddings, include_semantic=variant in {"E2", "E3"}):
            score = {
                "E0": f["popularity"],
                "E1": sum(self.rules_weights[k] * f[k] for k in self.rules_weights),
                "E2": f["semantic"],
                "E3": sum(self.weights[k] * v for k, v in f.items()),
            }[variant]
            reasons = []
            matches = [i for i in profile.interests if self.tokens([i]) & self.tokens([p.category] + p.tags)]
            if matches:
                reasons.append("Совпадает с интересами: " + ", ".join(matches))
            if p.price_level is not None and f["budget"] == 1:
                reasons.append("Подходит по выбранному уровню бюджета.")
            if not reasons:
                reasons.append(
                    "Сходство текстов профиля и места."
                    if variant in {"E2", "E3"}
                    else "Рекомендация по доступным признакам каталога."
                )
            result.append(
                Recommendation(
                    poi_id=p.poi_id,
                    name=p.name,
                    score=float(np.clip(score, 0, 1)),
                    rank=1,
                    breakdown=ScoreBreakdown(**f),
                    reasons=reasons,
                    visit_duration_min=p.visit_duration_min,
                )
            )
        result.sort(key=lambda r: (-r.score, r.poi_id))
        for rank, r in enumerate(result, 1):
            r.rank = rank
        return result[:top_k]
