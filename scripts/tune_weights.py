import argparse
import itertools
from pathlib import Path
import yaml
from travelmind_ml.benchmark import add_arguments, benchmark_inputs, evaluate

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    add_arguments(p)
    p.add_argument("--out", default="configs/ranker.tuned.yaml")
    a = p.parse_args()
    if Path("reports/benchmark_freeze.test-access.json").exists():
        raise ValueError("Hold-out already accessed; tuning requires a new benchmark")
    pois, matrix, meta, profiles, split, labels, ranker = benchmark_inputs(a)
    profiles = {q: profiles[q] for q in split["dev"]}
    # Cache query vectors: grid search must not invoke the transformer for every weight combination.
    from travelmind_ml.text import profile_to_text

    texts = [profile_to_text(p) for p in profiles.values()]
    cached = dict(zip(texts, ranker.embedder.encode_queries(texts)))
    import numpy as np

    class Cached:
        def encode_queries(self, texts):
            return np.stack([cached[t] for t in texts])

    ranker.embedder = Cached()
    best = (-1, None)
    for values in itertools.product(range(11), repeat=4):
        remainder = 10 - sum(values)
        if remainder < 0:
            continue
        weights = dict(
            zip(
                ["semantic", "category", "budget", "popularity", "freshness"],
                [v / 10 for v in (*values, remainder)],
            )
        )
        ranker.weights = weights
        _, summary = evaluate(ranker, pois, matrix, profiles, labels, ("E3",))
        score = summary["E3"]["NDCG@10"]
        if score > best[0]:
            best = (score, weights)
    ranker.config.update(weights=best[1], weights_version="dev-tuned-v1")
    Path(a.out).write_text(
        yaml.safe_dump(ranker.config, allow_unicode=True, sort_keys=False), encoding="utf-8", newline="\n"
    )
    print({"dev_ndcg": best[0], "weights": best[1], "output": a.out})
