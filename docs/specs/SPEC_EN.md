# TravelMind technical specification: original MVP requirements, version 1.0

**Subject:** TravelMind MVP POI data pipeline, recommendation engine, and integration prototype.

**Version:** 1.0

**Status:** original normative implementation specification.

**Owner:** ML Engineer

**MVP geography:** Moscow

**Purpose:** define the functional and machine-learning architecture required for an engineer or autonomous coding agent to implement a reproducible prototype.

**Editorial revision date:** 2026-10-26.

This document preserves the original version 1.0 (v1) requirements. Its hypotheses, target values, and acceptance criteria are normative statements of the original specification; they do not establish achieved results. The current implementation status and limitations are documented in the [implementation status report](../../reports/implementation_status.md). This editorial revision does not alter requirements, thresholds, data schemas, or historical examples.

**Terminology.** MVP denotes the minimum viable product; POI denotes a point of interest; ML denotes machine learning; LLM denotes a large language model; API denotes an application programming interface. A baseline is a reference model for comparison. An embedding is a vector representation of text. A ranker determines the ordering of candidate POIs. A benchmark comprises evaluation profiles and relevance labels. The development set (`dev`) supports model selection and tuning; the held-out test set (`test`) supports final evaluation. Canonical records represent POIs after normalization and deduplication. Original identifiers, formulas, commands, and examples are retained.

**Comparison of language versions.** The [Russian version](TZ_rus.txt) and this version retain original differences in requirement strength in Sections 8, 21, 37, and 49. Section 37 of the Russian version also refers to statistical significance, whereas the English version refers to practical significance. This editorial revision does not reconcile these normative differences; the language versions should not be treated as fully equivalent.

---

## 1. Project objective

TravelMind is a personalized city-trip planning service.

A user provides:

* destination city;
* interests;
* categories or activities to avoid;
* budget;
* travel pace;
* optional free-text preferences.

The system must:

1. identify relevant POIs;
2. rank them according to personalized utility;
3. explain why each POI was recommended;
4. pass the POI utility score to the itinerary optimization component;
5. record interaction events for future model improvement.

The MVP architecture does not provide for an LLM agent to generate unsupported information about tourist attractions.

The core architectural rule is:

POI facts must originate from structured data sources. Machine-learning models rank existing POIs. Route optimization is deterministic. If an LLM is used, its role is restricted to natural-language interpretation and explanation.

---

## 2. MVP hypothesis

The MVP must test the following hypothesis:

> A small traveler profile is sufficient to automatically generate a shortlist of Moscow POIs that is measurably more relevant than a popularity or rule-based baseline and can be used as input to an automatic itinerary optimizer.

The technical MVP is considered successful when:

* a reproducible POI dataset exists;
* a human-labelled benchmark exists;
* baseline recommenders are implemented;
* a semantic/contextual ranker is implemented;
* the recommender is accessible through HTTP API;
* experiments are reproducible;
* recommendation interactions can be stored for future collaborative learning;
* the final ranker outperforms simple baselines on a hold-out test set, or the team explicitly chooses the simpler baseline when the more complex model does not provide measurable value.

---

## 3. MVP scope

The MVP includes:

* Moscow only;
* POI ingestion from OpenStreetMap;
* Wikidata enrichment;
* data normalization;
* POI deduplication;
* stable canonical `poi_id` generation;
* dataset quality reporting;
* benchmark trip profiles;
* human relevance labels;
* popularity baseline;
* rule-based baseline;
* semantic retrieval;
* contextual hybrid ranking;
* offline evaluation;
* FastAPI recommendation service;
* recommendation event contract;
* interface between recommender utility score and route optimizer;
* simple single-day route optimizer or an integration mock.

---

## 4. MVP non-goals

The following are explicitly out of scope:

* ALS;
* collaborative filtering;
* reinforcement learning;
* embedding-model fine-tuning;
* LLM fine-tuning;
* multi-city support;
* production billing;
* production authentication;
* real-time web scraping;
* Yandex Maps scraping;
* 2GIS scraping;
* neural route optimization;
* a dedicated vector database;
* Kafka;
* Kubernetes;
* microservice decomposition;
* automatic visit detection;
* live traffic optimization.

Any of these additions must be treated as a separate post-MVP task.

---

## 5. Target architecture

```text
OpenStreetMap
      │
      ▼
Raw POI ingestion
      │
      ▼
Wikidata enrichment
      │
      ▼
Normalization
      │
      ▼
Deduplication
      │
      ▼
Canonical POI Dataset
      │
      ├──────────────► Embedding preparation
      │                        │
      │                        ▼
      │                Recommendation Engine
      │                        │
Trip Profile ──────────────────┤
                               │
                               ▼
                         Ranked POIs
                               │
               ┌───────────────┴───────────────┐
               ▼                               ▼
         UI / Backend                    Route Optimizer
               │
               ▼
         Interaction Events
```

A standalone ML prototype may use:

```text
FastAPI
+
CSV/Parquet
+
.npy embeddings
```

PostgreSQL and pgvector are not required to complete the ML prototype.

---

## 6. Recommended technology stack

Required language:

```text
Python 3.11+
```

Recommended libraries:

```text
pandas
numpy
requests
PyYAML
RapidFuzz
sentence-transformers
scikit-learn
FastAPI
Pydantic
uvicorn
pytest
OR-Tools
```

Dependencies must be pinned using `pyproject.toml`, a lock file, or a versioned `requirements.txt`.

---

## 7. Repository structure

```text
travelmind-ml/
│
├── configs/
│   ├── pois_moscow.yaml
│   └── ranker.yaml
│
├── data/
│   ├── raw/
│   ├── external/
│   ├── processed/
│   ├── benchmark/
│   └── final/
│
├── reports/
│
├── scripts/
│   ├── build_pois.py
│   ├── validate_pois.py
│   ├── prepare_embeddings.py
│   ├── experiment.py
│   ├── tune_weights.py
│   └── run_benchmark.py
│
├── src/travelmind_ml/
│   ├── ingestion/
│   ├── embeddings.py
│   ├── ranker.py
│   ├── baselines.py
│   ├── metrics.py
│   ├── explanations.py
│   ├── optimizer.py
│   ├── schemas.py
│   └── service.py
│
└── tests/
```

---

## 8. POI sources

### 8.1. OpenStreetMap

OpenStreetMap is the primary geographic POI source.

The initial MVP ingestion must include:

```text
tourism=attraction
tourism=museum
tourism=gallery
tourism=viewpoint
tourism=artwork

leisure=park
leisure=garden

amenity=arts_centre
amenity=theatre
amenity=marketplace

historic=*
```

Cafes, restaurants, and bars must not be included in the initial ingestion version.

They should be implemented as a separate pipeline after the quality of the initial dataset has been evaluated.

---

## 9. Wikidata enrichment

If an OSM POI contains a `wikidata` identifier, the implementation must retrieve Wikidata metadata.

Required fields:

```text
RU label
EN label fallback

RU description
EN description fallback

P856 official website
P18 image
P373 Commons category
P31 instance of

ruwiki sitelink
enwiki sitelink

total sitelink count
last revision identifier
```

Requests must be batched.

A separate HTTP request per POI is prohibited when the upstream API supports batch retrieval.

---

## 10. Data lineage

Source provenance must be retained throughout processing.

For every canonical POI it must be possible to identify:

* which OSM records contributed to it;
* which Wikidata entity was used;
* which records were merged during deduplication;
* which fields originated from a source;
* which fields were generated heuristically.

---

## 11. Raw OSM contract

Minimum schema of:

```text
data/processed/osm_pois.csv
```

| Field            | Type     | Nullable | Description         |
| ---------------- | -------- | -------: | ------------------- |
| source_record_id | string   |       no | `osm:{type}:{id}`   |
| source           | string   |       no | `openstreetmap`     |
| city             | string   |       no | `Москва`            |
| name_osm         | string   |       no | POI name            |
| name_ru_osm      | string   |      yes | OSM `name:ru`       |
| latitude         | float    |       no | WGS84               |
| longitude        | float    |       no | WGS84               |
| category_osm     | string   |       no | normalized category |
| description_osm  | string   |      yes | description         |
| opening_hours    | string   |      yes | raw OSM value       |
| website_osm      | string   |      yes | website             |
| wikidata_id      | string   |      yes | `Q...`              |
| wikipedia_osm    | string   |      yes | Wikipedia reference |
| wheelchair       | string   |      yes | accessibility       |
| fee              | string   |      yes | fee/no fee          |
| operator         | string   |      yes | operator            |
| osm_version      | integer  |      yes | OSM version         |
| osm_timestamp    | datetime |      yes | OSM timestamp       |
| fetched_at       | datetime |       no | ingestion timestamp |

---

## 12. Canonical category taxonomy

Only the following categories are valid for MVP:

```text
museum
art
attraction
viewpoint
park
history
theatre
market
other
```

Downstream systems must never depend directly on raw OSM taxonomy.

---

## 13. POI normalization

Name precedence:

```text
OSM name:ru
→
OSM name
→
Wikidata RU label
→
Wikidata EN label
```

Description precedence:

```text
OSM RU/generic description
→
Wikidata RU description
→
Wikidata EN description
```

Website precedence:

```text
OSM website
→
OSM contact:website
→
Wikidata P856
```

---

## 14. Name normalization

An additional `normalized_name` must be generated for entity resolution.

Required transformations:

```text
Unicode NFKC normalization
lowercase
ё → е
punctuation → whitespace
multiple whitespace → one whitespace
trim
```

The original display `name` must remain unchanged.

---

## 15. Deduplication rules

Deduplication must be deterministic and auditable.

### 15.1. Rule A: identical Wikidata identifiers

Two records with the same non-null `wikidata_id` represent the same POI.

### 15.2. Rule B: exact normalized-name match and geographical proximity

If:

```text
normalized_name A == normalized_name B
```

and:

```text
distance <= 150 m
```

the records are merged.

### 15.3. Rule C: approximate name match and geographical proximity

If:

```text
distance <= 40 m
```

and:

```text
RapidFuzz WRatio >= 95
```

the records are merged.

All merge decisions must be recorded in:

```text
reports/dedup_audit.csv
```

Required fields:

```text
reason
left_source_record_id
right_source_record_id
distance_m
name_similarity
```

---

## 16. Canonical POI ID

An OSM ID must not be used as the TravelMind primary identifier.

Format:

```text
poi_<stable_hash>
```

The identifier must:

* remain stable across repeated builds using the same source data;
* not depend on row numbers;
* not depend on DataFrame order;
* contain no personal data.

Recommended approach:

```text
UUID5(namespace, stable_source_identifier)
```

---

## 17. Final `pois.csv` contract

File:

```text
data/final/pois.csv
```

Required schema:

| Field                 | Type             | Nullable | Constraint         |
| --------------------- | ---------------- | -------: | ------------------ |
| poi_id                | string           |       no | unique             |
| source_record_ids     | JSON string      |       no | source IDs         |
| source_count          | integer          |       no | >=1                |
| city                  | string           |       no | `Москва`           |
| name                  | string           |       no | non-empty          |
| description           | string           |      yes |                    |
| category              | enum             |       no | canonical taxonomy |
| tags                  | JSON/string list |      yes |                    |
| latitude              | float            |       no | -90…90             |
| longitude             | float            |       no | -180…180           |
| opening_hours         | string           |      yes |                    |
| website               | string           |      yes |                    |
| wheelchair            | string           |      yes |                    |
| fee                   | string           |      yes |                    |
| wikidata_id           | string           |      yes |                    |
| wikipedia_ru_title    | string           |      yes |                    |
| wikidata_image        | string           |      yes |                    |
| price_level           | integer          |      yes | 0–4                |
| rating                | float            |      yes | 0–5                |
| freshness_score       | float            |      yes | 0–1                |
| visit_duration_min    | integer          |       no | >0                 |
| visit_duration_source | string           |       no | lineage            |
| popularity_proxy      | float            |       no | 0–1                |
| popularity_source     | string           |       no |                    |
| completeness_score    | float            |       no | 0–1                |

---

## 18. Unknown data policy

The implementation must never fabricate factual values.

Unknown rating:

```text
rating = null
```

Unknown price:

```text
price_level = null
```

Unknown freshness:

```text
freshness_score = null
```

Popularity must never be presented as a rating.

---

## 19. Visit duration heuristic

Until behavioral data becomes available:

```text
museum       120
art           90
attraction    60
viewpoint     30
park          90
history       45
theatre      150
market        60
other         60
```

All generated values must include:

```text
visit_duration_source = category_heuristic_v1
```

---

## 20. Popularity proxy

The following derived feature is allowed:

```text
raw = log1p(wikidata_sitelinks)
```

normalized to:

```text
0…1
```

The field must be named:

```text
popularity_proxy
```

It must never be called `rating`.

---

## 21. POI quality gates

The build must terminate with an error if any mandatory quality criterion is violated.

Mandatory quality criteria:

```text
duplicate poi_id = 0

missing name = 0%

missing coordinates <= 1%

invalid latitude/longitude = 0

missing canonical category <= 2%
```

Additional target metrics and warning indicators:

```text
description missing <= 60%

POIs outside expected Moscow bounding box <= 1%

Wikidata coverage must be reported

opening_hours coverage must be reported

website coverage must be reported
```

Minimum canonical dataset size:

```text
>= 500 POIs
```

Preferred target:

```text
1000–2000 POIs
```

At least:

```text
6 canonical categories
```

must be represented.

---

## 22. Quality reports

The pipeline must generate:

```text
reports/quality_report.json
reports/quality_report.md
```

Reports must include:

```text
rows before deduplication
rows after deduplication
removed duplicates

missing values by field
missing percentage by field

category distribution

invalid coordinates

outside-bbox count

Wikidata coverage
description coverage
opening_hours coverage
website coverage

duplicate poi_id count

hard-gate results

overall PASS/FAIL status
```

---

## 23. Offline mode

Following the initial network ingestion, the following command must execute successfully:

```bash
python scripts/build_pois.py \
  --config configs/pois_moscow.yaml \
  --offline
```

HTTP requests are prohibited in offline mode.

The pipeline must rebuild:

```text
normalization
deduplication
canonical IDs
quality reports
final pois.csv
```

from locally cached source data.

---

## 24. Benchmark dataset

Offline recommendation evaluation requires at least:

```text
40 trip profiles
```

Each profile must be judged against at least:

```text
25 candidate POIs
```

Minimum total:

```text
1000 profile–POI relevance judgments
```

At least 20% of profiles should preferably receive labels from two independent annotators.

---

## 25. Trip profile contract

File:

```text
data/benchmark/profiles.csv
```

Schema:

| Field        | Type        | Required |
| ------------ | ----------- | -------: |
| query_id     | string      |      yes |
| city         | string      |      yes |
| interests    | list        |      yes |
| avoid_tags   | list        |       no |
| budget_level | integer 0–4 |       no |
| pace         | enum        |      yes |
| free_text    | string      |       no |

Valid `pace` values:

```text
relaxed
balanced
active
```

Example:

```json
{
  "query_id": "q001",
  "city": "Москва",
  "interests": [
    "contemporary art",
    "architecture",
    "coffee"
  ],
  "avoid_tags": [
    "nightlife"
  ],
  "budget_level": 2,
  "pace": "relaxed",
  "free_text": "I want unusual places and would prefer to avoid large crowds"
}
```

---

## 26. Human relevance contract

File:

```text
data/benchmark/judgements.csv
```

Schema:

```text
query_id
poi_id
relevance
annotator_id
```

Scale:

```text
0 — completely irrelevant
1 — weak match / probably would not visit
2 — relevant / plausible choice
3 — strong match / actively want to visit
```

For Precision metrics:

```text
relevance >= 2
```

means relevant.

---

## 27. Dev/test policy

The ranking model defined by this specification does not require a conventional training set.

The benchmark must be split by `query_id`:

```text
70% dev
30% test
```

The same `query_id` must never appear in both sets.

The development set (`dev`) is used for:

```text
feature experiments
weight selection
model comparison
debugging
```

The test set (`test`) is used only for final evaluation.

Once test metrics have been inspected, changing weights and reporting the same test set as independent evaluation is prohibited.

---

## 28. Required experiments

The following experiments are mandatory:

```text
E0 — Popularity baseline

E1 — Rules/tags baseline

E2 — Semantic embedding model

E3 — Semantic + contextual hybrid
```

Results for the final model must be accompanied by baseline comparisons.

---

## 29. Embedding model

Initial model:

```text
intfloat/multilingual-e5-small
```

Queries must use:

```text
query: <trip profile text>
```

POIs must use:

```text
passage: <poi text>
```

POI embeddings must be precomputed offline.

Recomputing the entire POI catalogue for every recommendation request is prohibited.

---

## 30. POI text representation

Minimum template:

```text
{name}.
{description}.
Category: {category}.
Tags: {tags}.
```

Unknown or fabricated facts must not be included.

---

## 31. Trip profile text representation

Minimum template:

```text
City: {city}.
Interests: {interests}.
Avoid: {avoid_tags}.
Pace: {pace}.
Budget: {budget_level}.
Additional preferences: {free_text}.
```

The template must have an explicit version.

---

## 32. Hard filters

Hard filters must execute before ranking.

Required filters:

```text
POI city == trip city

coordinates must exist

explicitly avoided category/tag → exclude POI
```

A hard constraint must never be implemented only as a lower ML score.

---

## 33. Semantic score

Cosine similarity is used as the semantic similarity measure.

With normalized embeddings:

```text
semantic_raw = dot(query_embedding, poi_embedding)
```

Before combining with contextual features it must be mapped to `0…1`.

Allowed implementation:

```text
semantic = clip((semantic_raw + 1) / 2, 0, 1)
```

---

## 34. Contextual features

Minimum feature set:

```text
semantic_similarity
category_match
budget_fit
popularity_proxy
freshness
```

If `price_level` is unknown:

```text
budget_fit = 0.5
```

If `freshness_score` is unknown:

```text
freshness = 0.5
```

A missing feature value must not automatically be assigned the lowest possible score.

---

## 35. Initial hybrid formula

Initial ranking formula:

```text
score =
    0.55 * semantic
  + 0.20 * category_match
  + 0.10 * budget_fit
  + 0.08 * popularity_proxy
  + 0.07 * freshness
```

Every feature must be normalized to:

```text
0…1
```

Weight coefficients must be stored in configuration files.

Defining weight coefficients directly in the ranking implementation is prohibited.

---

## 36. Weight tuning

Weight tuning is allowed only on the dev set.

Objective:

```text
maximize mean NDCG@10
```

Selected weights must be frozen before final test evaluation.

---

## 37. Offline ML metrics

Required metrics:

```text
Precision@5
NDCG@10
```

Recommended additional metrics:

```text
Recall@10
MRR
catalog coverage
```

Project target:

```text
Precision@5 >= 0.85
NDCG@10 >= 0.75
```

These values are target metrics; failure to attain them does not, by itself, preclude acceptance of the MVP.

The primary model acceptance requirement is:

```text
E3 NDCG@10 > E0 NDCG@10
```

and:

```text
E3 NDCG@10 >= E1 NDCG@10
```

If E3 does not demonstrate a practically meaningful improvement over E1, the MVP should use the simpler E1/E2 solution. Model complexity alone does not justify selection of E3.

Preferred practical gain:

```text
E3 NDCG@10 >= E1 + 0.03 absolute
```

---

## 38. Experiment report

Every benchmark run must record:

```text
experiment_id
timestamp

dataset_version
profile_dataset_version

embedding_model
ranker_version
feature_version
weights_version

Precision@5
NDCG@10

latency p50
latency p95
```

The final experiment report must compare E0–E3 in one table.

---

## 39. Recommendation API

Service technology:

```text
FastAPI
```

Health endpoint:

```http
GET /health
```

Response:

```json
{
  "status": "ok",
  "model_loaded": true,
  "poi_count": 1250,
  "model_version": "content-context-v1"
}
```

---

## 40. `POST /v1/recommend`

Request:

```json
{
  "profile": {
    "city": "Москва",
    "interests": [
      "contemporary art",
      "architecture"
    ],
    "avoid_tags": [
      "nightlife"
    ],
    "budget_level": 2,
    "pace": "relaxed",
    "free_text": "I want unusual places without heavy tourist crowds"
  },
  "top_k": 10
}
```

Validation:

```text
top_k >= 1
top_k <= 50
city is required
interests must be non-empty
```

---

## 41. Recommendation response

```json
{
  "recommendation_run_id": "rec_...",
  "model_version": "content-context-v1",
  "items": [
    {
      "poi_id": "poi_...",
      "name": "Example POI",
      "score": 0.8421,
      "rank": 1,
      "breakdown": {
        "semantic": 0.91,
        "category": 0.80,
        "budget": 1.00,
        "popularity": 0.60,
        "freshness": 0.50
      },
      "reasons": [
        "matches interest: contemporary art",
        "fits selected budget"
      ]
    }
  ]
}
```

`score` and all breakdown values must be numeric.

An explanation must never contain a factual claim that is absent from POI data or calculated features.

---

## 42. Explainability

The default MVP explanation layer must be deterministic.

Example:

```text
Matches your interest in contemporary art.
Fits your selected budget level.
```

An LLM explanation layer is optional.

If an LLM is used, it may receive only trusted POI evidence and must not modify the ranking.

---

## 43. Performance requirements

For API requests processed after model initialization on a standard CPU:

Target:

```text
p50 <= 200 ms
p95 <= 500 ms
```

for a catalogue of up to 5000 POIs.

Model initialization and embedding loading are excluded from request latency.

Catalogue embeddings must be loaded only once at process startup.

---

## 44. Recommendation event contract

Backend/UI integration must support:

```text
recommendation_impression
recommendation_open
add_to_route
exclude_recommendation
replace_item
visit_confirmed
```

Minimum event payload:

```json
{
  "event_id": "evt_...",
  "event_type": "add_to_route",
  "timestamp": "ISO-8601",
  "anonymous_user_id": "usr_...",
  "trip_id": "trip_...",
  "recommendation_run_id": "rec_...",
  "poi_id": "poi_...",
  "rank": 3,
  "model_version": "content-context-v1"
}
```

`anonymous_user_id` must be pseudonymous.

---

## 45. Online product metrics

After integration the system must support at least:

**Accepted Recommendation Rate**

```text
unique add_to_route
/
unique recommendation impressions
```

**Replacement Rate**

```text
replaced itinerary items
/
generated itinerary items
```

Recommended additional metrics:

```text
recommendation open rate
catalog coverage
repeat recommendation rate
```

---

## 46. Route optimizer boundary

The recommendation engine does not determine the final route.

It returns:

```text
poi_id
utility score
visit duration
optional metadata
```

The optimizer receives:

```text
candidate POIs
utility scores
travel-time matrix
day start/end
opening hours
visit duration
mandatory POIs
```

The optimizer must maximize user utility while satisfying constraints.

---

## 47. Route optimizer prototype contract

Request:

```json
{
  "day_start_min": 600,
  "day_end_min": 1260,
  "pois": [
    {
      "poi_id": "poi_1",
      "utility": 0.91,
      "visit_duration_min": 90
    }
  ],
  "travel_time_matrix_min": [
    [0, 15],
    [15, 0]
  ]
}
```

Response:

```json
{
  "selected_pois": [
    "poi_1"
  ],
  "total_utility": 0.91,
  "total_travel_time_min": 0
}
```

OR-Tools is allowed for the MVP implementation.

---

## 48. Versioning

Every recommendation run must be reproducible.

The following versions must be retained:

```text
dataset_version
embedding_model_version
profile_template_version
feature_version
weights_version
ranker_version
```

Example:

```text
dataset:
moscow-poi-2026-09-16

embedding:
multilingual-e5-small

profile-template:
v1

features:
v1

weights:
v3

ranker:
content-context-v1.2
```

---

## 49. Logging

The service must log:

```text
request_id
recommendation_run_id
model_version
candidate_count
returned_count
latency_ms
errors
```

Operational logs should not retain the complete user `free_text` unless explicitly required.

---

## 50. Testing requirements

Required unit tests:

```text
OSM parser
coordinate extraction
category mapping
name normalization
Wikidata parsing
same-Wikidata deduplication
exact-name deduplication
fuzzy-name deduplication
stable poi_id
quality gates
Precision@K
NDCG@K
hard filters
ranker scoring
API validation
```

At least one end-to-end test is required:

```text
synthetic OSM
→
mock enrichment
→
normalization
→
deduplication
→
final pois.csv
→
embedding/ranking
→
API response
```

---

## 51. Reproducibility

The following command must complete successfully:

```bash
pytest -q
```

The repository must document the complete sequence:

```bash
python scripts/build_pois.py ...

python scripts/prepare_embeddings.py ...

python scripts/experiment.py ...

uvicorn travelmind_ml.service:app ...
```

An engineer unfamiliar with the repository must be able to execute these commands without modifying the application source code.

---

## 52. Data licensing

OpenStreetMap attribution is mandatory.

The repository must contain:

```text
DATA_SOURCES.md
```

with:

```text
source
license
access date
used fields
attribution requirement
```

Wikidata must be documented separately.

Data obtained by scraping Yandex Maps or 2GIS must not be included without a separate legal/product decision.

---

## 53. Privacy

The human benchmark must not contain real user names.

Allowed sources:

```text
synthetic profiles
anonymous profiles
consented research profiles
```

Do not store:

```text
email
phone
real full name
exact home address
```

unless such information is explicitly required.

---

## 54. Acceptance criteria for the POI pipeline

The POI pipeline is complete when:

```text
>= 500 canonical Moscow POIs

all hard quality gates PASS

duplicate poi_id = 0

dedup audit generated

quality report generated

offline rebuild performs zero HTTP calls

stable IDs verified

all tests pass
```

---

## 55. Acceptance criteria for the ML benchmark

The benchmark is complete when:

```text
>= 40 profiles

>= 1000 judgments

fixed dev/test split exists

E0–E3 evaluated

Precision@5 calculated

NDCG@10 calculated

experiment versions/config saved
```

---

## 56. Acceptance criteria for the recommendation API

The API is complete when:

```text
/health works

/v1/recommend works

hard filters are enforced

feature breakdown is returned

model_version is returned

same input + same versions produces deterministic ranking

warm p95 <= 500 ms on the target dataset

API tests pass
```

---

## 57. Acceptance criteria for the full prototype

The MVP prototype is considered complete when:

```text
1. The POI dataset can be rebuilt with one documented command.

2. The dataset passes quality gates.

3. Embeddings can be generated with a separate command.

4. E0–E3 benchmark is reproducible.

5. The final model configuration is frozen.

6. HTTP API returns ranked POIs.

7. Recommendation score can be consumed by the route optimizer.

8. The interaction-event contract is defined.

9. Unit and E2E tests pass.

10. README contains a complete clean-start procedure.
```

---

## 58. Required implementation order

Implementation must proceed in the following order:

```text
M1
POI ingestion

M2
Normalization + deduplication + quality reports

M3
Manual POI quality inspection

M4
Benchmark profiles + human labels

M5
Popularity/rule baselines

M6
Embedding baseline

M7
Hybrid contextual ranker

M8
Weight tuning on dev

M9
Final hold-out test evaluation

M10
Recommendation API

M11
Interaction event integration

M12
Route optimizer integration

M13
Final experiment report
```

Implementation of M6–M9 must not begin until the data-quality activities in M1–M3 are complete.

---

## 59. Required final deliverables

The implementation owner must deliver:

```text
data/final/pois.csv

reports/quality_report.md
reports/quality_report.json
reports/dedup_audit.csv

data/benchmark/profiles.csv
data/benchmark/judgements.csv
fixed dev/test split

precomputed POI embeddings

E0–E3 experiment comparison

final ranker configuration

FastAPI service

interaction event schema

tests

README.md

DATA_SOURCES.md
```

---

## 60. Decision principle

If a more complex technical solution does not demonstrate measurable improvement over a simpler solution, the simpler solution must be selected for the MVP.

Priority order:

```text
correctness
→
reproducibility
→
data quality
→
measurable ranking quality
→
latency
→
architectural simplicity
→
model sophistication
```

Model complexity is not itself a project objective.
