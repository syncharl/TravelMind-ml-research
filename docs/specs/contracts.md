# Контракты интеграции

Источник истины — Pydantic-модели и генерируемый OpenAPI. Рядом лежат JSON Schema запроса/ответа рекомендаций, события и маршрута.

## Рекомендации

`GET /health` сообщает готовность загруженной модели и число POI. Несовместимые артефакты останавливают startup.

`POST /v1/recommend` принимает profile и top_k (1–50). city обязателен; поддерживается только Москва. interests — непустой список непустых строк; budget_level — 0–4; pace — relaxed/balanced/active либо null. Пустая подходящая выборка возвращается как items: [].

Ответ: recommendation_run_id, model_version, validation_status, versions и items. У каждого item: poi_id, name, score, rank, numeric breakdown, reasons, visit_duration_min. Score передаётся оптимизатору как utility. Координаты и raw opening_hours доступны в canonical каталоге по poi_id.

## События

```json
{
  "event_id": "evt_unique",
  "event_type": "add_to_route",
  "timestamp": "2026-09-17T12:00:00Z",
  "anonymous_user_id": "usr_random",
  "trip_id": "trip_random",
  "recommendation_run_id": "rec_FROM_RESPONSE",
  "poi_id": "poi_FROM_RESPONSE",
  "rank": 1,
  "model_version": "content-context-v1"
}
```

Поддерживаются recommendation_impression, recommendation_open, add_to_route, exclude_recommendation, replace_item, visit_confirmed и itinerary_item_created. Последние два события создания/замены элемента маршрута (`itinerary_item_created`, `replace_item`) требуют itinerary_item_id. `visit_confirmed` — явное подтверждение, не автоматически установленный визит.

Для создания/замены UI сохраняет стабильный itinerary_item_id и связывает событие с реально выданным POI. Run, poi_id, rank и model_version проверяются; несуществующие связи и повтор event_id с другим payload дают 409. Одинаковый повтор возвращает duplicate.

Accepted Recommendation Rate считает уникальные `(anonymous_user_id, trip_id, recommendation_run_id, poi_id)` с add_to_route среди известных impressions. Replacement Rate считает уникальные `(trip_id, itinerary_item_id)` с replace_item среди созданных элементов. Нулевой знаменатель даёт null; несопоставленные события считаются отдельно. CLI: `uv run python scripts/online_metrics.py`.

## Маршрут

`POST /v1/route/optimize` принимает day_start_min/day_end_min, POI с utility/visit_duration_min, optional open_minute/close_minute/mandatory и матрицу времени. Отсчёт — минуты локального дня; полночь не пересекается. Матрица неотрицательная, квадратная, размером N+1, с нулевой диагональю; индекс 0 — старт/финиш.

Ответ: status, selected_pois в порядке посещения, total_utility, total_travel_time_min, schedule с arrival/departure, warnings. Время ожидания допустимо, уход из POI должен предшествовать закрытию. Неизвестные часы дают предупреждение. `infeasible` означает доказанную невыполнимость, `search_limit` — отсутствие найденного решения в бюджете поиска.

## Московский веб-прототип

Веб-приложение использует отдельный экземпляр FastAPI. `GET /api/catalog` возвращает число мест, список методов и три примера из пилота. `POST /api/search` принимает `query` и `method`, по умолчанию E2. Ответ содержит метод, происхождение выдачи (`snapshot` или `live`), добавления к запросу и упорядоченные карточки. `GET /health` сообщает число мест и готовность семантического индекса. Для нового запроса без лексических совпадений BM25 возвращает пустой список. Точные запросы трёх примеров обслуживаются из зафиксированной выдачи. Для нового текста BM25 и популярность работают без весов, а семантические методы используют E5 закреплённой ревизии.
