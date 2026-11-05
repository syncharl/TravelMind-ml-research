# Техническое задание TravelMind: исходная спецификация MVP, версия 1.0

**Предмет спецификации:** конвейер обработки данных о туристических объектах, рекомендательная система и интеграционный прототип TravelMind MVP.

**Версия:** 1.0

**Статус:** исходная нормативная спецификация реализации.

**Исполнитель:** инженер по машинному обучению.

**Целевая география MVP:** Москва

**Назначение документа:** определить требования к воспроизводимому прототипу, его функциональной архитектуре и компонентам машинного обучения для реализации инженером или автономным программным агентом.

**Дата редакционного оформления:** 2026-10-26.

Настоящий документ сохраняет исходные требования версии 1.0 (v1). Указанные гипотезы, целевые значения и критерии приёмки являются нормативными положениями исходной спецификации и не подтверждают достигнутые результаты. Фактическое состояние реализации и ограничения приведены в [отчёте о состоянии реализации](../../reports/implementation_status.md). Редакционное оформление не изменяет требования, пороговые значения, схемы данных и исторические примеры.

**Термины и обозначения.** MVP — минимально жизнеспособный продукт; POI (point of interest) — туристический объект; ML — машинное обучение; LLM — большая языковая модель; API — программный интерфейс. Базовая модель (baseline) служит для сравнения качества; векторное представление текста (embedding) используется для семантического поиска; модель ранжирования (ranker) определяет порядок объектов. Набор данных для сравнительной оценки (benchmark) содержит профили поездок и разметку релевантности. Выборка разработки (`dev`) используется для настройки, отложенная тестовая выборка (`test`, hold-out) — для итоговой оценки. Каноническая запись представляет объект после нормализации и устранения дубликатов. Обозначения в схемах, формулах, командах и примерах сохранены в исходном виде.

**Сопоставление языковых версий.** В [английской версии](TZ_eng.txt) сохранены исходные различия в степени обязательности требований разделов 8, 21, 37 и 49. В разделе 37 русская версия также упоминает статистическую значимость, а английская — практическую значимость. Настоящая редактура не согласовывает эти нормативные различия; языковые версии не следует считать полностью эквивалентными.

---

## 1. Цель проекта

TravelMind представляет собой сервис персонализированного планирования городских поездок.

Пользователь задаёт параметры поездки:

* город;
* интересы;
* нежелательные категории;
* бюджет;
* темп;
* свободное текстовое описание предпочтений.

Система должна:

1. отобрать релевантные туристические объекты (POI);
2. ранжировать их по персональной полезности;
3. объяснить причины рекомендации;
4. передать оценку полезности каждого объекта модулю построения маршрута;
5. сохранить события взаимодействия для последующего улучшения модели.

Архитектура MVP не предусматривает самостоятельное формирование сведений о туристических объектах агентом на основе большой языковой модели (LLM).

Основное архитектурное правило:

Данные об объектах поступают только из структурированных источников. Модель машинного обучения ранжирует существующие объекты. Оптимизатор маршрута работает детерминированно. При использовании LLM её функции ограничиваются интерпретацией текста и формированием объяснений.

---

## 2. Исследовательская гипотеза и критерии технической готовности

Необходимо проверить гипотезу:

> На основании краткого профиля путешественника возможно автоматически сформировать список московских туристических объектов, релевантность которого заметно превышает релевантность результатов базовых методов, основанных на популярности или правилах. Полученный список может использоваться для автоматического построения маршрута.

MVP считается успешным с технической точки зрения, если:

* сформирован воспроизводимый набор данных о туристических объектах;
* сформирован набор данных с человеческой разметкой для сравнительной оценки;
* реализованы базовые модели сравнения;
* реализована модель ранжирования с семантическими и контекстными признаками;
* модель корректно работает через HTTP API;
* результаты воспроизводимы;
* предусмотрено сохранение событий взаимодействия с рекомендациями для последующего коллаборативного обучения;
* итоговая модель ранжирования превосходит простые базовые модели на отложенной тестовой выборке либо команда документирует выбор более простой базовой модели для эксплуатации в составе MVP.

---

## 3. Состав минимально жизнеспособного продукта

В MVP входят:

* Москва как единственный город;
* загрузка данных об объектах из OpenStreetMap;
* обогащение данных средствами Wikidata;
* нормализация данных;
* дедупликация POI;
* формирование стабильного канонического идентификатора `poi_id`;
* отчёт о качестве данных;
* профили поездок для сравнительной оценки;
* человеческая разметка релевантности;
* базовая модель, основанная на популярности объектов;
* базовая модель, основанная на правилах;
* семантический поиск;
* гибридное ранжирование с учётом контекстных признаков;
* оценка качества на заранее подготовленных данных;
* сервис рекомендаций на основе FastAPI;
* контракт событий взаимодействия с рекомендациями;
* интерфейс передачи оценок полезности оптимизатору маршрута;
* простой оптимизатор однодневного маршрута либо его имитационная реализация для проверки интеграции.

---

## 4. Функции, исключённые из состава MVP

В состав требований к MVP не входят:

* метод чередующихся наименьших квадратов (ALS);
* коллаборативная фильтрация;
* обучение с подкреплением;
* дообучение модели векторного представления текста;
* дообучение большой языковой модели;
* поддержка нескольких городов;
* биллинг для промышленной эксплуатации;
* аутентификация для промышленной эксплуатации;
* автоматизированный сбор данных с веб-страниц в реальном времени;
* автоматизированный сбор данных с веб-страниц Яндекс Карт;
* автоматизированный сбор данных с веб-страниц 2GIS;
* собственная нейросеть для маршрутизации;
* полноценная векторная база данных;
* Kafka;
* Kubernetes;
* микросервисная архитектура;
* автоматическое определение факта посещения POI;
* оптимизация маршрутов с учётом дорожной обстановки в реальном времени.

Добавление любого из перечисленных компонентов должно рассматриваться как отдельная задача после завершения MVP.

---

## 5. Архитектура MVP

Целевая логическая схема:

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

Для автономного прототипа машинного обучения допускается следующая конфигурация:

```text
FastAPI
  +
CSV/Parquet
  +
.npy embeddings
```

PostgreSQL/pgvector для завершения ML-прототипа не требуется.

---

## 6. Рекомендуемый технологический стек

Обязательный язык ML-контура:

```text
Python 3.11+
```

Рекомендуемые библиотеки:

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

Версии должны быть зафиксированы в `pyproject.toml`, файле фиксации зависимостей либо `requirements.txt`.

---

## 7. Структура проекта

Минимальная структура:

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

## 8. Источники данных об объектах

### 8.1. OpenStreetMap

OpenStreetMap является основным источником географических POI.

На этапе MVP извлекаются следующие категории объектов:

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

Кафе, рестораны и бары не включаются в первую версию конвейера загрузки данных.

Их подключение должно выполняться отдельным конвейером после анализа качества первой версии данных.

---

## 9. Обогащение данных средствами Wikidata

Если запись об объекте OpenStreetMap содержит идентификатор `wikidata`, необходимо запросить соответствующие данные Wikidata.

Необходимо извлечь:

```text
label RU
label EN fallback

description RU
description EN fallback

P856 official website
P18 image
P373 Commons category
P31 instance of

ruwiki sitelink
enwiki sitelink

total sitelinks
last revision identifier
```

Запросы должны выполняться пакетно.

Отдельные HTTP-запросы для каждого объекта запрещены, если API источника поддерживает пакетное получение данных.

---

## 10. Прослеживаемость происхождения данных

Сведения о происхождении данных должны сохраняться.

Для каждого канонического объекта должна обеспечиваться возможность установить:

* исходный объект OpenStreetMap;
* использованный идентификатор Wikidata;
* записи, объединённые при устранении дубликатов;
* признаки, полученные непосредственно из источников;
* признаки, рассчитанные с применением эвристик.

---

## 11. Контракт исходных данных OpenStreetMap

Минимальная схема файла `processed/osm_pois.csv`:

| Поле             | Тип      | Nullable | Описание                  |
| ---------------- | -------- | -------: | ------------------------- |
| source_record_id | string   |       no | `osm:{type}:{id}`         |
| source           | string   |       no | `openstreetmap`           |
| city             | string   |       no | `Москва`                  |
| name_osm         | string   |       no | название                  |
| name_ru_osm      | string   |      yes | `name:ru`                 |
| latitude         | float    |       no | WGS84                     |
| longitude        | float    |       no | WGS84                     |
| category_osm     | string   |       no | нормализованная категория |
| description_osm  | string   |      yes | описание                  |
| opening_hours    | string   |      yes | исходная строка OSM       |
| website_osm      | string   |      yes | сайт                      |
| wikidata_id      | string   |      yes | `Q...`                    |
| wikipedia_osm    | string   |      yes | Wikipedia reference       |
| wheelchair       | string   |      yes | accessibility             |
| fee              | string   |      yes | fee/no fee                |
| operator         | string   |      yes | оператор                  |
| osm_version      | integer  |      yes | версия OSM                |
| osm_timestamp    | datetime |      yes | timestamp OSM             |
| fetched_at       | datetime |       no | время ingestion           |

---

## 12. Каноническая классификация объектов

В MVP допустимы только следующие значения категорий:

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

Категории компонентов последующей обработки не должны зависеть от исходных тегов OpenStreetMap.

---

## 13. Нормализация данных об объектах

Приоритет источников названия объекта:

```text
name:ru from OSM
→
name from OSM
→
Wikidata RU label
→
Wikidata EN label
```

Приоритет источников описания объекта:

```text
OSM Russian/generic description
→
Wikidata RU description
→
Wikidata EN description
```

Приоритет источников адреса веб-сайта:

```text
OSM website
→
OSM contact:website
→
Wikidata P856
```

---

## 14. Нормализация строк

Для сопоставления записей об одном объекте необходимо дополнительно формировать нормализованное имя `normalized_name`.

Обязательные преобразования:

```text
Unicode NFKC normalization
lowercase
ё → е
punctuation → whitespace
multiple whitespace → one whitespace
trim
```

Исходное отображаемое `name` изменять нельзя.

---

## 15. Правила устранения дубликатов

Устранение дубликатов должно быть детерминированным и допускать проверку принятых решений по журналу операций.

### 15.1. Правило A: совпадение идентификатора Wikidata

Если две записи имеют одинаковый непустой `wikidata_id`, они считаются одним POI.

### 15.2. Правило B: точное совпадение имени и географическая близость

Если:

```text
normalized_name A == normalized_name B
```

и расстояние:

```text
<= 150 m
```

записи считаются кандидатами на дублирование и объединяются.

### 15.3. Правило C: нечёткое совпадение имени и географическая близость

Если:

```text
distance <= 40 m
```

и:

```text
RapidFuzz WRatio >= 95
```

записи объединяются.

Все операции объединения должны регистрироваться в файле:

```text
reports/dedup_audit.csv
```

Минимальная схема:

```text
reason
left_source_record_id
right_source_record_id
distance_m
name_similarity
```

---

## 16. Канонический идентификатор объекта

Использование идентификатора OpenStreetMap в качестве основного идентификатора объекта в продукте не допускается.

Формат:

```text
poi_<stable_hash>
```

Идентификатор должен:

* быть стабильным между повторными запусками на одинаковых исходных данных;
* не зависеть от номера строки;
* не зависеть от сортировки DataFrame;
* не содержать персональных данных.

Рекомендуемая реализация:

```text
UUID5(namespace, stable_source_identifier)
```

---

## 17. Контракт итогового файла `pois.csv`

Файл:

```text
data/final/pois.csv
```

Обязательная схема:

| Поле                  | Тип              | Nullable | Ограничение        |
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

## 18. Обработка неизвестных значений

Запрещено искусственно формировать значения, представляемые как фактические сведения об объекте.

Если пользовательский рейтинг неизвестен:

```text
rating = null
```

Если цена неизвестна:

```text
price_level = null
```

Если показатель актуальности данных неизвестен:

```text
freshness_score = null
```

Подмена пользовательского рейтинга оценкой популярности не допускается.

---

## 19. Эвристическая оценка продолжительности посещения

До получения данных о поведении пользователей применяется следующая эвристическая оценка:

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

Для всех таких записей:

```text
visit_duration_source = category_heuristic_v1
```

---

## 20. Косвенный показатель популярности

Допускается вычисление:

```text
raw = log1p(wikidata_sitelinks)
```

с последующей нормализацией в диапазон:

```text
0…1
```

Название поля обязательно:

```text
popularity_proxy
```

Запрещено называть этот признак `rating`.

---

## 21. Критерии контроля качества данных

Конвейер должен завершаться с ошибкой при нарушении любого обязательного критерия качества.

Обязательные критерии качества:

```text
duplicate poi_id = 0

missing name = 0%

missing coordinates <= 1%

invalid latitude/longitude = 0

missing canonical category <= 2%
```

Дополнительные целевые показатели и показатели для предупреждений:

```text
description missing <= 60%

POI outside expected Moscow bbox <= 1%

Wikidata coverage should be reported

opening_hours coverage should be reported

website coverage should be reported
```

Минимальный размер итогового набора данных для завершения этапа загрузки в MVP:

```text
>= 500 canonical POI
```

Рекомендуемый целевой размер:

```text
1000–2000 POI
```

Должно присутствовать не менее:

```text
6 canonical categories
```

---

## 22. Отчёт о качестве данных

Конвейер должен формировать следующие отчёты:

```text
reports/quality_report.json
reports/quality_report.md
```

Отчёт должен содержать следующие сведения:

```text
rows before dedup
rows after dedup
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

duplicate poi_id

hard gate status

overall status PASS/FAIL
```

---

## 23. Автономный режим обработки данных

После первоначальной загрузки данных по сети должна быть доступна следующая команда:

```bash
python scripts/build_pois.py \
  --config configs/pois_moscow.yaml \
  --offline
```

В автономном режиме запрещены любые HTTP-запросы.

Конвейер должен полностью повторять следующие этапы и формировать соответствующие результаты:

```text
normalization
deduplication
canonical IDs
quality report
final pois.csv
```

на основе локального кэша исходных данных.

---

## 24. Набор данных для оценки качества рекомендаций

Для оценки качества рекомендаций на подготовленных данных необходимо сформировать не менее:

```text
40 trip profiles
```

Для каждого профиля необходимо разметить релевантность не менее чем:

```text
25 candidate POI
```

Минимальный состав:

```text
1000 profile–POI relevance judgments
```

Не менее чем для 20% профилей рекомендуется получить разметку от двух независимых разметчиков.

---

## 25. Контракт профиля поездки

Файл:

```text
data/benchmark/profiles.csv
```

Схема:

| Поле         | Тип         | Обязательно |
| ------------ | ----------- | ----------: |
| query_id     | string      |         yes |
| city         | string      |         yes |
| interests    | list        |         yes |
| avoid_tags   | list        |          no |
| budget_level | integer 0–4 |          no |
| pace         | enum        |         yes |
| free_text    | string      |          no |

`pace`:

```text
relaxed
balanced
active
```

Пример:

```json
{
  "query_id": "q001",
  "city": "Москва",
  "interests": [
    "современное искусство",
    "архитектура",
    "кофе"
  ],
  "avoid_tags": [
    "ночная жизнь"
  ],
  "budget_level": 2,
  "pace": "relaxed",
  "free_text": "Хочу необычные места и не люблю большие толпы"
}
```

---

## 26. Контракт ручной разметки релевантности

Файл:

```text
data/benchmark/judgements.csv
```

Схема:

```text
query_id
poi_id
relevance
annotator_id
```

Шкала:

```text
0 — completely irrelevant
1 — weak match / probably would not visit
2 — relevant / plausible choice
3 — strong match / would actively want to visit
```

При расчёте метрики Precision условие:

```text
relevance >= 2
```

определяет релевантную пару «профиль — объект».

---

## 27. Правила использования выборок разработки и тестирования

Для предусмотренной спецификацией модели ранжирования обучающая выборка не требуется.

Набор данных с человеческой разметкой разделяется по идентификатору профиля `query_id`, а не по отдельным строкам:

```text
70% dev
30% test
```

Присутствие одного и того же `query_id` в выборке разработки (`dev`) и тестовой выборке (`test`) запрещено.

Выборка разработки (`dev`) используется для следующих задач:

```text
feature experiments
weight selection
model comparison
debugging
```

Тестовая выборка (`test`) используется только для итоговой оценки.

После ознакомления с метриками на тестовой выборке запрещено изменять веса и повторно представлять оценку на той же выборке как независимую.

---

## 28. Обязательные сравнительные эксперименты

Обязательны четыре эксперимента:

```text
E0 — Popularity baseline

E1 — Rules/tags baseline

E2 — Semantic embedding model

E3 — Semantic + contextual hybrid
```

Представление результата итоговой модели без сравнения с базовыми методами не допускается.

---

## 29. Модель векторного представления текста

Исходная модель:

```text
intfloat/multilingual-e5-small
```

Для представления запроса обязательно использовать следующий префикс:

```text
query: <trip profile text>
```

Для представления объекта используется следующий префикс:

```text
passage: <poi text>
```

Векторные представления объектов должны вычисляться заранее, вне обработки пользовательских запросов.

Пересчёт векторных представлений всего каталога при каждом запросе рекомендаций запрещён.

---

## 30. Текстовое представление объекта

Минимальное текстовое представление объекта:

```text
{name}.
{description}.
Категория: {category}.
Теги: {tags}.
```

Включение неизвестных или вымышленных фактов в текст для векторного представления не допускается.

---

## 31. Текстовое представление профиля поездки

Минимальный шаблон:

```text
Город: {city}.
Интересы: {interests}.
Избегать: {avoid_tags}.
Темп: {pace}.
Бюджет: {budget_level}.
Дополнительные пожелания: {free_text}.
```

Для шаблона необходимо вести учёт версий.

---

## 32. Жёсткие ограничения при отборе объектов

Фильтрация по жёстким ограничениям выполняется до ранжирования.

Минимальный состав:

```text
POI city == trip city

coordinates must exist

explicit avoided category/tag → POI excluded
```

Реализация жёсткого ограничения исключительно через уменьшение оценки модели машинного обучения запрещена.

---

## 33. Оценка семантического сходства

В качестве меры семантического сходства используется косинусное сходство.

Для нормализованных векторных представлений оценка рассчитывается следующим образом:

```text
semantic_raw = dot(query_embedding, poi_embedding)
```

Для объединения с контекстными признаками оценка должна быть приведена к диапазону `0…1`.

Допустимый вариант:

```text
semantic = clip((semantic_raw + 1) / 2, 0, 1)
```

---

## 34. Контекстные признаки

Минимальные признаки:

```text
semantic_similarity
category_match
budget_fit
popularity_proxy
freshness
```

Если `price_level` неизвестен:

```text
budget_fit = 0.5
```

Если `freshness_score` неизвестен:

```text
freshness = 0.5
```

Отсутствие значения признака не должно автоматически трактоваться как его наихудшее допустимое значение.

---

## 35. Исходная формула гибридного ранжирования

Начальная формула:

```text
score =
    0.55 * semantic
  + 0.20 * category_match
  + 0.10 * budget_fit
  + 0.08 * popularity_proxy
  + 0.07 * freshness
```

Значения всех признаков должны находиться в диапазоне:

```text
0…1
```

Весовые коэффициенты должны храниться в файле конфигурации.

Задание весовых коэффициентов непосредственно в исходном коде прикладной логики запрещено.

---

## 36. Подбор весовых коэффициентов

Подбор весовых коэффициентов выполняется только на выборке разработки (`dev`).

Целевая функция:

```text
maximize mean NDCG@10
```

Выбранные весовые коэффициенты фиксируются до оценки на тестовой выборке.

---

## 37. Метрики качества на размеченных данных

Обязательные метрики:

```text
Precision@5
NDCG@10
```

Дополнительно желательно:

```text
Recall@10
MRR
catalog coverage
```

Целевые значения метрик проекта:

```text
Precision@5 >= 0.85
NDCG@10 >= 0.75
```

Указанные значения являются целевыми показателями; их недостижение само по себе не исключает готовность MVP.

Основной критерий приёмки модели:

```text
E3 NDCG@10 > E0 NDCG@10
```

и:

```text
E3 NDCG@10 >= E1 NDCG@10
```

Если преимущество E3 над E1 не является статистически или практически значимым, в составе MVP должен использоваться более простой вариант E1/E2. Сложность E3 сама по себе не является основанием для его выбора.

Желательное практическое преимущество:

```text
E3 NDCG@10 >= E1 + 0.03 absolute
```

---

## 38. Отчёт об эксперименте

При каждом запуске сравнительного эксперимента необходимо сохранять следующие сведения:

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

Итоговый отчёт должен содержать сопоставление E0–E3 в единой таблице.

---

## 39. Программный интерфейс сервиса рекомендаций

Сервис:

```text
FastAPI
```

Метод программного интерфейса:

```http
GET /health
```

Ответ:

```json
{
  "status": "ok",
  "model_loaded": true,
  "poi_count": 1250,
  "model_version": "content-context-v1"
}
```

---

## 40. Запрос рекомендаций: `POST /v1/recommend`

Запрос:

```json
{
  "profile": {
    "city": "Москва",
    "interests": [
      "современное искусство",
      "архитектура"
    ],
    "avoid_tags": [
      "ночная жизнь"
    ],
    "budget_level": 2,
    "pace": "relaxed",
    "free_text": "Хочу необычные места без большого количества туристов"
  },
  "top_k": 10
}
```

Условия валидации:

```text
top_k >= 1
top_k <= 50
city required
interests required and non-empty
```

---

## 41. Формат ответа сервиса рекомендаций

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

Поле `score` и все поля детализации оценки `breakdown` должны содержать числовые значения.

Объяснение не должно содержать фактические утверждения, отсутствующие в данных об объекте или в рассчитанных признаках.

---

## 42. Объяснение рекомендаций

В MVP объяснение рекомендации должно формироваться детерминированно.

Пример:

```text
Совпадает с вашим интересом «современное искусство».
Подходит по выбранному уровню бюджета.
```

Объяснение на основе LLM допускается как дополнительный компонент и не является обязательным.

При использовании LLM модель получает только подтверждённые сведения об объекте и не имеет права изменять его позицию в ранжировании.

---

## 43. Требования к производительности

Для запросов API после инициализации модели на стандартном центральном процессоре:

Целевые показатели:

```text
p50 <= 200 ms
p95 <= 500 ms
```

Для каталога до 5000 POI.

Инициализация модели и загрузка векторных представлений не включаются в измеряемое время обработки запроса.

Векторные представления каталога должны загружаться однократно при запуске процесса.

---

## 44. Контракт событий взаимодействия с рекомендациями

Серверная часть и пользовательский интерфейс должны обеспечивать сохранение следующих событий:

```text
recommendation_impression
recommendation_open
add_to_route
exclude_recommendation
replace_item
visit_confirmed
```

Минимальная схема события:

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

`anonymous_user_id` должен быть псевдонимизирован.

---

## 45. Метрики пользовательского взаимодействия

После интеграции должны рассчитываться минимум:

**Доля принятых рекомендаций (Accepted Recommendation Rate)**

```text
unique add_to_route
/
unique recommendation impressions
```

**Доля заменённых элементов маршрута (Replacement Rate)**

```text
replaced itinerary items
/
generated itinerary items
```

Дополнительные:

```text
recommendation open rate
catalog coverage
repeat recommendation rate
```

---

## 46. Границы ответственности оптимизатора маршрута

Рекомендательная система не определяет окончательный маршрут.

Он возвращает:

```text
poi_id
utility score
visit duration
optional metadata
```

Оптимизатор получает следующие данные:

```text
candidate POIs
utility scores
travel-time matrix
day start/end
opening hours
visit duration
mandatory POIs
```

Оптимизатор должен максимизировать полезность маршрута для пользователя с учётом заданных ограничений.

---

## 47. Контракт прототипа оптимизатора маршрута

Запрос:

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

Ответ:

```json
{
  "selected_pois": [
    "poi_1"
  ],
  "total_utility": 0.91,
  "total_travel_time_min": 0
}
```

На MVP разрешено использовать OR-Tools.

---

## 48. Управление версиями

Каждый запуск формирования рекомендаций должен быть воспроизводим.

Необходимо хранить:

```text
dataset_version
embedding_model_version
profile_template_version
feature_version
weights_version
ranker_version
```

Пример:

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

## 49. Журналирование

Сервис должен регистрировать следующие сведения в журнале:

```text
request_id
recommendation_run_id
model_version
candidate_count
returned_count
latency_ms
errors
```

В журналах, предназначенных для эксплуатации, запрещено без необходимости сохранять полный пользовательский текст `free_text`.

---

## 50. Требования к тестированию

Обязательный минимальный набор модульных тестов должен охватывать:

```text
OSM parser
coordinate extraction
category mapping
name normalization
Wikidata parsing
dedup same-Wikidata
dedup exact-name
dedup fuzzy-name
stable poi_id
quality gates
Precision@K
NDCG@K
hard filters
ranker scoring
API validation
```

Также требуется не менее одного сквозного интеграционного теста:

```text
synthetic OSM
→
enrichment mock
→
normalization
→
dedup
→
final pois.csv
→
embedding/ranking
→
API response
```

---

## 51. Воспроизводимость

Команда:

```bash
pytest -q
```

должна завершаться успешно.

Должна существовать документированная последовательность:

```bash
python scripts/build_pois.py ...

python scripts/prepare_embeddings.py ...

python scripts/experiment.py ...

uvicorn travelmind_ml.service:app ...
```

Инженер, впервые работающий с репозиторием, должен иметь возможность выполнить эти команды без изменения исходного кода.

---

## 52. Лицензии и источники данных

Указание OpenStreetMap в качестве источника данных обязательно.

В репозитории должен существовать файл:

```text
DATA_SOURCES.md
```

с указанием:

```text
source
license
access date
used fields
attribution requirement
```

Wikidata должен быть указан отдельно.

Включение в набор данных сведений, полученных автоматизированным сбором с веб-страниц Яндекс Карт или 2GIS, запрещено без отдельного юридического решения команды.

---

## 53. Защита персональных данных

Набор данных с человеческой разметкой не должен содержать реальные имена пользователей.

Разрешены:

```text
synthetic profiles
anonymous profiles
consented research profiles
```

Запрещено хранить:

```text
email
phone
real full name
exact home address
```

если эти сведения не требуются для проведения сравнительной оценки.

---

## 54. Критерии готовности конвейера обработки данных

Конвейер обработки данных об объектах считается готовым при выполнении следующих условий:

```text
>= 500 canonical Moscow POIs

hard quality gates PASS

duplicate poi_id = 0

dedup audit generated

quality report generated

offline rebuild works without HTTP

stable IDs verified

tests pass
```

---

## 55. Критерии готовности оценки качества рекомендаций

Набор данных и процедура сравнительной оценки считаются готовыми при выполнении следующих условий:

```text
>= 40 profiles

>= 1000 judgments

dev/test split fixed

E0–E3 evaluated

Precision@5 calculated

NDCG@10 calculated

experiment config/version saved
```

---

## 56. Критерии готовности программного интерфейса рекомендаций

Программный интерфейс считается готовым при выполнении следующих условий:

```text
/health works

/v1/recommend works

hard filters applied

breakdown returned

model_version returned

same input + same version produces deterministic ranking

warm p95 <= 500 ms for target dataset

API tests pass
```

---

## 57. Критерии готовности прототипа

Прототип MVP считается готовым при выполнении следующих условий:

```text
1. POI dataset собирается одной командой.

2. Dataset проходит quality gates.

3. Embeddings генерируются отдельной командой.

4. Benchmark E0–E3 воспроизводим.

5. Финальная модель зафиксирована.

6. HTTP API возвращает ranked POIs.

7. Recommendation score можно передать optimizer.

8. Event contract определен.

9. Unit + E2E tests проходят.

10. README содержит полный сценарий запуска с нуля.
```

---

## 58. Порядок реализации

Работы должны выполняться строго в следующем порядке:

```text
M1
POI ingestion

M2
Normalization + dedup + quality report

M3
Manual POI inspection

M4
Benchmark profiles + labels

M5
Popularity/rule baselines

M6
Embedding baseline

M7
Hybrid contextual ranker

M8
Weight tuning on dev

M9
Final test evaluation

M10
Recommendation API

M11
Event contract integration

M12
Route optimizer integration

M13
Final experiment report
```

Начало этапов M6–M9 до завершения работ по обеспечению качества данных на этапах M1–M3 не допускается.

---

## 59. Требуемые итоговые артефакты

Исполнитель должен передать:

```text
data/final/pois.csv

reports/quality_report.md
reports/quality_report.json
reports/dedup_audit.csv

data/benchmark/profiles.csv
data/benchmark/judgements.csv
dev/test split

precomputed POI embeddings

experiment comparison E0–E3

final ranker config

FastAPI service

event schema

tests

README.md

DATA_SOURCES.md
```

---

## 60. Принцип выбора технических решений

Если сложное решение не демонстрирует измеримое преимущество над более простым решением, для MVP используется более простое решение.

Приоритет:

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

Сложность модели сама по себе не является целью проекта.
