# TravelMind

Персональное планирование городских путешествий. Первый этап — **Москва**: проверяем, помогает ли небольшой профиль интересов подобрать полезные места и собрать маршрут на день.

**Статус: работающий технический прототип; качество ML ожидает человеческой разметки.** Начальные веса E3 не обучены и не признаны лучшими. Финальных Precision@5 / NDCG@10 пока нет.

## Что уже доступно

- Воспроизводимый каталог OpenStreetMap + Wikidata, нормализация, дедупликация, quality gates и lineage.
- E0 popularity, E1 rules, E2 multilingual E5, E3 contextual hybrid; общий набор hard filters.
- FastAPI-рекомендации, объяснения, SQLite-события и OR-Tools-маршрут на один день.
- 40 профилей и пакет слепой ручной разметки; команды dev tuning, freeze и однократного test.

Проверенные числа и ограничения: [результаты](reports/implementation_status.md), [качество данных](reports/quality_report.md), [latency](reports/latency.json), [инспекция данных](reports/poi_inspection.md).

## Установка

Нужны Python **3.12** и [uv](https://docs.astral.sh/uv/getting-started/installation/). Команды выполнять из корня репозитория.

```bash
git clone https://github.com/Virchenko/TravelMind.git
cd TravelMind
git switch codex/mvp-prototype
uv sync --frozen
uv run pytest -q
uv run ruff check src scripts tests
```

Доступ к репозиторию и его Releases требует GitHub-авторизации команды. Основная разработка находится в Draft PR; `main` до ревью содержит стартовый README.

## Данные и модель

Полная сборка с открытых источников:

```bash
uv run python scripts/build_pois.py --config configs/pois_moscow.yaml
uv run python scripts/validate_pois.py
uv run python scripts/prepare_embeddings.py --revision 614241f622f53c4eeff9890bdc4f31cfecc418b3
```

Первый запуск требует сети: Overpass, Wikidata и Hugging Face. E5 работает на CPU; модель загружается в локальный Hugging Face cache. Ревизия модели, хеши данных и порядок POI записываются в манифесты.

Готовый проверенный snapshot опубликован в Releases как prerelease `prototype-data-2026-09-17`. В нём лежат исходные ответы, canonical CSV, lineage, embeddings и пакет разметки. Загрузка и проверка:

```bash
gh release download prototype-data-2026-09-17 --pattern 'travelmind-*.tar.gz' --pattern 'SHA256SUMS' --dir artifacts
uv run python scripts/restore_artifacts.py --directory artifacts
uv run python scripts/download_model.py
```

Веса Hugging Face не дублируются в GitHub-архиве; `download_model.py` загружает ровно ревизию из embedding manifest. После первой загрузки API работает без сети.

Offline-пересборка из исходных кешей:

```bash
uv run python scripts/build_pois.py --config configs/pois_moscow.yaml --offline
uv run python scripts/validate_pois.py
```

Offline-сборка не делает HTTP-запросов и требует оба исходных кеша. Обновление данных меняет dataset hash; старые embeddings после этого не подходят — пересчитайте их.

## Запуск и запросы

```bash
HF_HUB_OFFLINE=1 uv run uvicorn travelmind_ml.service:app --host 127.0.0.1 --port 8000
```

Документация API: <http://127.0.0.1:8000/docs>. `GET /health` подтверждает успешную загрузку каталога и модели.

```bash
curl http://127.0.0.1:8000/v1/recommend \
  -H 'Content-Type: application/json' \
  -d '{"profile":{"city":"Москва","interests":["музеи","современное искусство"],"avoid_tags":["рынки"],"budget_level":2,"pace":"balanced","free_text":"Интересует история города"},"top_k":10}'
```

`score` — utility для ранжирования, **не вероятность и не процент совпадения**. Координаты и категории берутся из каталога. Неизвестные цены и свежесть не заменяются выдуманными значениями. Термины вроде «без толп» влияют только на текстовое сходство; сервис не подтверждает фактическую загруженность мест.

```bash
curl http://127.0.0.1:8000/v1/route/optimize \
  -H 'Content-Type: application/json' \
  -d '{"day_start_min":600,"day_end_min":780,"pois":[{"poi_id":"poi_example","utility":0.9,"visit_duration_min":90,"mandatory":true,"open_minute":600,"close_minute":780}],"travel_time_matrix_min":[[0,15],[15,0]]}'
```

Для N мест нужна матрица `(N+1) × (N+1)`: индекс 0 — старт/финиш; затем места в порядке `pois`. Матрицу предоставляет вызывающая сторона. Длительность визита входит в расписание, возвращение — во время пути. Неизвестные часы возвращаются предупреждением; сырые строки OSM автоматически не интерпретируются. Невыполнимые обязательные места дают `infeasible`, исчерпание поиска — `search_limit`.

События отправляются в `POST /v1/events` с идентификаторами и рангом из ответа рекомендаций. Примеры и JSON Schema: [контракты](docs/specs/contracts.md). Повтор того же `event_id` идемпотентен, конфликтующий payload даёт 409. Показ и создание элемента маршрута фиксирует вызывающий UI/backend, сам HTTP-ответ не считается показом.

## Разметка и эксперименты

```bash
uv run python scripts/prepare_annotation.py
```

Откройте `data/annotation/annotation.html` в браузере. Работа локальная; CSV экспортируется кнопкой. Команда должна оценить пары, часть — двумя независимыми людьми. Инструкция: [human benchmark](docs/research/benchmark.md).

```bash
uv run python scripts/import_annotations.py /path/to/annotator1.csv /path/to/annotator2.csv
uv run python scripts/tune_weights.py --out configs/ranker.tuned.yaml
uv run python scripts/run_benchmark.py --split dev --config configs/ranker.tuned.yaml
uv run python scripts/run_benchmark.py --freeze --config configs/ranker.tuned.yaml
uv run python scripts/run_benchmark.py --split test --config configs/ranker.tuned.yaml
```

До получения ≥1000 реальных оценённых пар команды экспериментов завершаются ошибкой. Конфликты разметки и неоценённые top-K также блокируют измерение. После test нельзя изменять веса и повторно называть этот набор независимым. Финальный выбор модели оформляется отдельным изменением конфигурации по отчёту.

## Проверки

```bash
uv run pytest -q
uv run ruff check src scripts tests
uv run python scripts/measure_latency.py
```

Unit/E2E используют синтетические источники и тестовый embedder; тестовая модель запрещена в обычном API. Последняя команда выполняет реальные HTTP-запросы с E5, требует подготовленных артефактов и использует временную базу событий.

Параметры: `POI_PATH`, `EMBEDDINGS_DIR`, `RANKER_CONFIG`, `TAXONOMY_CONFIG`, `EVENTS_DB`. По умолчанию данные находятся в `data/`, пользовательские события — в `data/events/events.sqlite` и исключены из Git.

## Навигация для команды

- [Концепция и roadmap](docs/product/README.md)
- [44 пользовательские истории](docs/product/backlog.md)
- [Русское исходное ТЗ](docs/specs/TZ_rus.txt)
- [Архитектура и решения](docs/architecture/README.md)
- [Приёмка и границы](reports/implementation_status.md)
- [Источники и лицензии](DATA_SOURCES.md)

Frontend, аккаунты, сохранение поездок, PDF, платёжная система и облачный запуск — следующие этапы. Это локальный прототип без production-аутентификации.

## Docker

```bash
docker build -t travelmind .
docker run --rm -p 127.0.0.1:8000:8000 \
  -v "$PWD/data:/app/data" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface:ro" \
  travelmind
```

Данные и модель подготовьте заранее указанными выше командами. События пишутся в подключённую папку data. CPU-сборка PyTorch для Linux зафиксирована отдельно от macOS.
