# Установка и локальный запуск

Все команды ниже — PowerShell из корня проекта. Python 3.12 и uv обязательны; системный Python 3.13 не соответствует `pyproject.toml`.

```powershell
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
uv sync --frozen
uv run ruff check src scripts tests
uv run ruff format --check src scripts tests
uv run pytest -q
uv build
```

Если установленная `.venv` уже готова, тесты можно выполнить через `& .venv/Scripts/python.exe -m pytest -q`. При ограниченном доступе к системной временной папке добавьте `--basetemp .pytest_tmp`.

## Проверенный архив v1

Сохранённый исследовательский commit находится в ветке `experiment_v1_results`. Для полной копии репозитория он уже доступен; shallow clone может потребовать `git fetch origin experiment_v1_results`. Упаковка читает commit, не меняет рабочее дерево и не запускает модели:

```powershell
uv run python scripts/archive_experiment.py package --revision a080e71df085808171b80dbdd35256b35fc53ab1
uv run python scripts/archive_experiment.py verify
uv run python scripts/archive_experiment.py restore --destination artifacts/v1/frozen
```

Архивы и `SHA256SUMS` появятся в `artifacts/v1/`. Если `artifacts/v1/frozen` уже существует и заполнена, restore намеренно остановится: используйте ранее проверенную папку либо новый пустой путь. `verify` проверяет архивы без перезаписи. Полный исходный код и рабочие копии можно отдельно распаковать с `--kind source --destination artifacts/v1/source`.

Git нормализовал переводы строк нескольких исходных файлов, поэтому упаковка отдельно создаёт frozen payload: CRLF восстанавливается только при точном совпадении с историческими SHA256. Данные, оценки и значения метрик не меняются. См. [манифест](../experiments/v1/manifest.json) и [описание v1](../experiments/v1/README.md).

GitHub Release с этими новыми архивами пока не опубликован. Старая инструкция скачивания `prototype-data-2026-09-17` из другого репозитория не является установкой v1 этой копии.

## Модель и API на snapshot v1

Первичная загрузка модели требует сети. В архиве есть embeddings POI, но нет весов Hugging Face:

```powershell
uv run python scripts/download_model.py --manifest artifacts/v1/frozen/data/benchmarks/v1/embeddings/manifest.json
$env:POI_PATH = 'artifacts/v1/frozen/data/benchmarks/v1/pois.csv'
$env:EMBEDDINGS_DIR = 'artifacts/v1/frozen/data/benchmarks/v1/embeddings'
$env:TAXONOMY_CONFIG = 'artifacts/v1/frozen/data/benchmarks/v1/taxonomy.yaml'
$env:RANKER_CONFIG = 'configs/ranker.yaml'
$env:EVENTS_DB = 'data/events/events.sqlite'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
uv run uvicorn travelmind_ml.service:app --host 127.0.0.1 --port 8000
```

Это демонстрация API с начальной конфигурацией E3, а не повтор финального теста и не утверждение о лучшей модели. Документация: <http://127.0.0.1:8000/docs>.

После задания этих же переменных окружения можно выполнить отдельную проверку без запуска HTTP-сервера:

```powershell
uv run python scripts/smoke_api.py --out reports/api_smoke.json
```

Она использует настоящую кешированную E5, проверяет health, рекомендации, запись/повтор события и простой маршрут через FastAPI TestClient. База событий создаётся отдельно в `artifacts/`. Benchmark-профили и разметка не читаются. Это проверка интеграции, а не измерение сетевой latency или качества рекомендаций.

В другом терминале:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
$requestBody = @{
    profile = @{
        city = 'Москва'
        interests = @('музеи', 'современное искусство')
        avoid_tags = @('рынки')
        budget_level = 2
        pace = 'balanced'
        free_text = 'Интересует история города'
    }
    top_k = 10
} | ConvertTo-Json -Depth 5
Invoke-RestMethod http://127.0.0.1:8000/v1/recommend -Method Post -ContentType 'application/json; charset=utf-8' -Body ([System.Text.Encoding]::UTF8.GetBytes($requestBody))
```

`score` — оценка для сортировки, не вероятность. API не подтверждает фактическую загруженность, открытость или бесплатность места. В v1 часть полей оценена/выведена, происхождение дополнений требует проверки.

Для маршрута передайте `POST /v1/route/optimize` матрицу времени `(N+1) × (N+1)`, где 0 — старт/финиш; сырые часы OSM автоматически в окна маршрута не преобразуются. События `POST /v1/events` должны ссылаться на run и POI из рекомендаций. Примеры: [контракты](specs/contracts.md).

## Новая сборка каталога

Эти команды создают новый рабочий каталог, не воспроизводят дополненный v1:

```powershell
uv run python scripts/build_pois.py --config configs/pois_moscow.yaml
uv run python scripts/validate_pois.py
uv run python scripts/prepare_embeddings.py --revision 614241f622f53c4eeff9890bdc4f31cfecc418b3
```

Нужна сеть для OSM/Wikidata/Hugging Face. `build_pois.py --offline` использует уже имеющиеся исходные кеши. Старый ingestion manifest нельзя считать проверкой изменённого CSV; не исправляйте его SHA вручную. Для новых профилей/разметки следуйте [v2](../experiments/v2/README.md), использованный test v1 закрыт.

## Docker и latency

Docker Desktop должен быть запущен. Данные и веса подготовьте заранее. Пример монтирует восстановленный snapshot как `/app/data`, а полный Hugging Face cache как read-only:

```powershell
docker build -t travelmind .
$snapshotPath = (Resolve-Path artifacts/v1/frozen/data/benchmarks/v1).Path
$modelCache = Join-Path $env:USERPROFILE '.cache/huggingface'
docker run --rm -p 127.0.0.1:8000:8000 --mount "type=bind,source=$snapshotPath,target=/app/data,readonly" --mount "type=bind,source=$modelCache,target=/root/.cache/huggingface,readonly" -e POI_PATH=/app/data/pois.csv -e EMBEDDINGS_DIR=/app/data/embeddings -e TAXONOMY_CONFIG=/app/data/taxonomy.yaml -e EVENTS_DB=/tmp/events.sqlite travelmind
```

События в этом примере временные. Для пилота нужна постоянная отдельная база. Локальная сборка контейнера в ходе аудита не проверена: движок Docker отсутствовал. CI предусматривает сборку на Linux.

`scripts/measure_latency.py` делает реальные HTTP-запросы и требует настоящую модель; проверка unit/E2E её не заменяет. Старый `reports/latency.json` относится к Apple M2 Pro и прежнему каталогу. После отделения E0/E1 нужны новые измерения с явно зафиксированными условиями; исторические latency v1 не пересчитаны.
