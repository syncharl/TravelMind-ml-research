"""Build a blind supplementary annotation form for the missing dev top-K pairs.

Run from the project root after `run_benchmark.py --split dev` reports
`Unjudged top-K`. The form uses the project's existing HTML template.
"""

import hashlib
import json
import math
import random
from pathlib import Path

from travelmind_ml.data import load_profiles
from travelmind_ml.embeddings import load_artifact


missing_path = Path("reports/additional_annotation_needed.json")
missing = json.loads(missing_path.read_text(encoding="utf-8"))
profiles = load_profiles("data/benchmark/profiles.csv")
pois, _, _ = load_artifact("data/final/pois.csv", "data/embeddings")
poi_by_id = {poi.poi_id: poi for poi in pois}

pairs = sorted({(row["query_id"], row["poi_id"]) for row in missing})
if not pairs:
    raise SystemExit("No missing pairs: supplementary annotation is not needed")

records = []
for query_id, poi_id in pairs:
    records.append(
        {
            "query_id": query_id,
            "poi_id": poi_id,
            "profile": profiles[query_id].model_dump(),
            "poi": poi_by_id[poi_id].model_dump(),
        }
    )

rng = random.Random(42)
rng.shuffle(records)
repeat = set(rng.sample(range(len(records)), math.ceil(len(records) * 0.2)))
tasks = [dict(record, task_id=f"extra-{i}", assignment="primary")
         for i, record in enumerate(records)]
tasks += [dict(records[i], task_id=f"extra-{i}-secondary", assignment="secondary")
          for i in sorted(repeat)]

serialized = json.dumps(tasks, ensure_ascii=False).replace("<", "\\u003c")
fingerprint = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]
template = Path("docs/research/annotation-template.html").read_text(encoding="utf-8")
html = template.replace("__TASK_DATA__", serialized).replace("__DATA_KEY__", fingerprint)
output = Path("data/annotation/additional_annotation.html")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(html, encoding="utf-8")
print(f"Supplementary annotation: {len(pairs)} unique pairs, "
      f"{len(repeat)} second reviews. Form: {output}")
