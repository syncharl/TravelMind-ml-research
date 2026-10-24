# TravelMind · Offline adjudication & Dataset Update

Набор совместим со структурой репозитория `syncharl/start_up_my_copy`, проверенной 20.10.2026. Исходный проект работает на Python 3.12 и `uv`. Все команды PowerShell выполняются **из корня репозитория**.

## 0. Установка

1. Сохраните резервную копию локального проекта (или сделайте commit своих изменений).
2. Распакуйте архив **в корень репозитория**, сохраняя папки `scripts/` и `docs/research/`.
3. Один раз выполните:

```powershell
uv run python scripts/enable_snapshot_taxonomy.py
uv run python -m compileall -q scripts
```

Первый скрипт аккуратно добавит поддержку `--taxonomy` в `src/travelmind_ml/benchmark.py` и внесёт `data/benchmarks/` в `.gitignore`. Он создаёт резервную копию `benchmark.py` с суффиксом `.before_snapshot_taxonomy.bak`. `data/benchmarks/` содержит крупные бинарные файлы и не должен случайно попадать в Git.

Зависимости берутся из уже установленного проекта TravelMind (`uv`), никаких отдельных npm-серверов нет.

## 1. Форма разрешения конфликтов

### 1.1. Сформировать отчёт конфликтов

Объедините оценки (эта команда также создаёт `reports/annotation_conflicts.json`):

```powershell
uv run python scripts/import_annotations.py `
  data/benchmark/judgements.csv `
  --out data/benchmark/judgements.checked.csv
```

**Не заменяйте автоматически** основной `judgements.csv` результатом проверки. Если уже импортировали оценки из нескольких CSV, передайте все необходимые файлы: нынешнюю основную разметку и новые экспорты.

### 1.2. Построить HTML-форму

```powershell
uv run python scripts/prepare_adjudication.py
Start-Process .\data\annotation\adjudication.html
```

Откроется офлайн-страница с профилем поездки, полями POI, решениями исходных оценщиков и выбором окончательной оценки 0–3. Введите ID координатора (например, `ann_03`).

Уже зафиксированные решения из `data/benchmark/adjudication.csv` будут показаны как выбранные. Не меняйте их без оснований. Выбор оценки автоматически сохраняется в localStorage текущего браузера; при очистке данных браузера он пропадёт.

### 1.3. Экспортировать и импортировать решения

Нажмите **«Экспорт CSV»**, сохраните файл как `data/annotation/adjudication_decisions.csv` (возможно, браузер сначала положит его в «Загрузки»).

```powershell
uv run python scripts/import_adjudication.py `
  data/annotation/adjudication_decisions.csv
```

По умолчанию импорт сохраняет предыдущие решения и запрещает менять их оценку. Если человек **осознанно пересмотрел** старое решение, проверьте его и используйте `--allow-changes`. Перед изменением CSV будет создана резервная копия `.bak.<UTC timestamp>`.

Важное различие: если один `annotator_id` дал противоречащие оценки одной паре, `import_annotations.py` завершится ошибкой раньше генерации отчёта. Это ошибка импорта/идентификаторов; исправьте первичные файлы. Adjudication предназначен для *разногласий разных аннотаторов*.

## 2. Первый запуск Dataset Update с уже изменённым pois.csv

### 2.1. Проверить CSV и совместимость эмбеддингов

Сначала проверьте Pydantic-схему, координаты и полноту каталога:

```powershell
uv run python scripts/validate_dataset.py --pois data/final/pois.csv
```

Отчёт появится в `reports/dataset_validation.json`. Проверка использует bbox из `configs/pois_moscow.yaml` и обнаруживает явные ошибки координат. Это не заменяет проверку источников и полный ingestion quality report.

```powershell
uv run python -c "from travelmind_ml.embeddings import load_artifact; p,m,meta = load_artifact('data/final/pois.csv','data/embeddings'); print('OK',len(p),'POIs',m.shape)"
```

Если получен `Dataset/embedding hash mismatch`, один раз **полностью** пересчитайте векторы текущего каталога:

```powershell
uv run python scripts/prepare_embeddings.py `
  --pois data/final/pois.csv `
  --out data/embeddings `
  --revision 614241f622f53c4eeff9890bdc4f31cfecc418b3
```

Это ревизия E5 из исходной документации; если проект использует другую, сохраните именно свою закреплённую ревизию. При нехватке модели в кеше может понадобиться доступ к Hugging Face.

**Не меняйте только hash в manifest.json** ради прохождения проверки: он удостоверяет соответствие настоящих векторов CSV.

### 2.2. Создать первую версию (baseline)

```powershell
uv run python scripts/dataset_update.py baseline --version v1
```

Появится `data/benchmarks/v1/`:

- `pois.csv` — зафиксированный каталог;
- `embeddings/` — матрица, порядок идентификаторов и манифест;
- `profiles.csv`, `split.json` — профили и разбиение;
- `judgements.csv`, `adjudication.csv` — соответствующие разметки;
- `ranker.yaml`, `taxonomy.yaml` — соответствующие настройки;
- `manifest.json` — контрольные SHA256 всего снимка.

Исходные файлы в `data/final/`, `data/embeddings/` и `data/benchmark/` остаются на месте.

**Если исходный CSV уже изменён, v1 зафиксирует *текущую* версию. Скрипты не способны восстановить давно утраченную старую версию.** Если старый snapshot сохранился в архиве/Release, его можно восстановить отдельно и использовать как baseline для сравнения.

### 2.3. Найти недостающую разметку и создать задания

```powershell
uv run python scripts/dataset_update.py audit `
  --dataset data/benchmarks/v1 `
  --split all `
  --out reports/v1_coverage.json `
  --html data/annotation/v1_missing.html
Start-Process .\data\annotation\v1_missing.html
```

Проверяются только top-10 текущих E0–E3 на профилях из обоих разделов — **без вычисления test-метрик**. В HTML не показываются score, позиция или модель. Выполните `primary` одним аннотатором и `secondary` другим человеком, не видевшим первую оценку. Скачайте результаты, например, как `data/annotation/primary_v1.csv` и `data/annotation/secondary_v1.csv`.

### 2.4. Импортировать новые оценки в v1

```powershell
uv run python scripts/import_annotations.py `
  data/benchmarks/v1/judgements.csv `
  data/annotation/primary_v1.csv `
  data/annotation/secondary_v1.csv `
  --out data/benchmarks/v1/judgements.updated.csv

Move-Item -Force `
  data/benchmarks/v1/judgements.updated.csv `
  data/benchmarks/v1/judgements.csv
```

При наличии конфликтов используйте форму для **этой** версии:

```powershell
uv run python scripts/prepare_adjudication.py `
  --profiles data/benchmarks/v1/profiles.csv `
  --pois data/benchmarks/v1/pois.csv `
  --existing data/benchmarks/v1/adjudication.csv `
  --out data/annotation/v1_adjudication.html

Start-Process .\data\annotation\v1_adjudication.html
```

После принятия решений:

```powershell
uv run python scripts/import_adjudication.py `
  data/annotation/adjudication_decisions.csv `
  --target data/benchmarks/v1/adjudication.csv
```

Убедитесь, что `reports/annotation_conflicts.json` соответствует **последнему** импорту для этой версии (его перезаписывает `import_annotations.py`). В промежутке не запускайте импорт других наборов данных.

### 2.5. Проверить покрытие повторно, запечатать версию и выполнить dev

```powershell
uv run python scripts/dataset_update.py audit `
  --dataset data/benchmarks/v1 --split all `
  --out reports/v1_coverage.json

uv run python scripts/dataset_update.py seal --dataset data/benchmarks/v1

uv run python scripts/run_snapshot_benchmark.py `
  --dataset data/benchmarks/v1 --split dev
```

`unjudged_top10_pairs` должно быть **0** для данного конфига; также должны быть удовлетворены пороги `>=40` профилей, `>=1000` уникальных пар, 20% двойных оценок. Текущий `benchmark_inputs()` проверяет последние три условия при фактическом запуске.

**Не запускайте `--split test`**, пока не подобраны веса, не закрыты все конфликты, не проверено покрытие итогового конфига и не выполнен `--freeze`.

## 3. Все последующие изменения pois.csv (v1 → v2)

1. Убедитесь, что предыдущая версия `v1` запечатана. Если правили её аннотации — после ревью повторите `seal`.
2. Отредактируйте **только рабочий** каталог `data/final/pois.csv`, сохраняя стабильные `poi_id` для тех же объектов.
3. Проверьте качество и изменения перед генерацией:

```powershell
uv run python scripts/validate_dataset.py --pois data/final/pois.csv
uv run python scripts/dataset_update.py diff `
  --baseline data/benchmarks/v1 `
  --pois data/final/pois.csv `
  --report reports/v1_to_v2_diff.json
```

Файл отчёта показывает добавленные, удалённые и изменённые POI, включая список изменившихся полей. `load_pois()` одновременно проверит Pydantic-схему, допустимые диапазоны, отсутствие дубликатов ID. **Это не равно полным ingestion quality gates из отчётов OSM/Wikidata.** Если вы меняли происхождение данных/координаты, выполните отдельную проверку источников и качества.

4. Создайте новую самостоятельную версию:

```powershell
uv run python scripts/dataset_update.py upgrade `
  --baseline data/benchmarks/v1 `
  --version v2 `
  --pois data/final/pois.csv
```

Обновление делает следующее:

- переносит `profiles`, `split`, `ranker`, `taxonomy` в v2;
- использует старые эмбеддинги только если идентификатор и текст `poi_to_text()` не изменились;
- **вычисляет новые векторы лишь для остальных POI** (та же версия E5, обычно из локального кеша);
- сохраняет `v2/embeddings/manifest.json` с новым SHA256 и порядком POI;
- переносит прежние оценки *только* для не изменившихся POI;
- убирает из актуальной разметки оценки всех изменённых и удалённых POI, записывая их в `v2/invalidated_annotations.csv` (с оценками и причиной);
- не трогает v1 и не присваивает отсутствующим оценкам `0`.

Если загрузка весов не работает и их нет локально, добавьте к `upgrade` `--allow-download`. Если изменилась функция `poi_to_text()` или сама семантика преобразования текста, используйте `--full-reembed` (полный пересчёт). Если же изменена **модель или её ревизия**, создайте отдельную экспериментальную ветку/набор эмбеддингов; автоматическое повторное использование старых векторов в таком случае не подходит.

5. Повторите пункты **2.3–2.5** для v2 (`--dataset data/benchmarks/v2`, `v2_missing.html`, `v2_coverage.json`).

## 4. Измерение, подбор весов и финальный test

Для обычного dev:

```powershell
uv run python scripts/run_snapshot_benchmark.py --dataset data/benchmarks/v2 --split dev
```

Если у вас есть отдельный файл обученных весов, укажите `--config configs/ranker.tuned.yaml` и в `audit`, и в `run_snapshot_benchmark.py`, чтобы сравнивались **одни и те же рекомендации**:

```powershell
uv run python scripts/dataset_update.py audit `
  --dataset data/benchmarks/v2 --split all `
  --config configs/ranker.tuned.yaml `
  --out reports/v2_tuned_coverage.json `
  --html data/annotation/v2_tuned_missing.html

uv run python scripts/run_snapshot_benchmark.py `
  --dataset data/benchmarks/v2 --split dev `
  --config configs/ranker.tuned.yaml
```

После окончательного решения и достаточной разметки:

```powershell
uv run python scripts/dataset_update.py seal --dataset data/benchmarks/v2
uv run python scripts/run_snapshot_benchmark.py --dataset data/benchmarks/v2 --freeze --config configs/ranker.tuned.yaml
uv run python scripts/run_snapshot_benchmark.py --dataset data/benchmarks/v2 --split test --config configs/ranker.tuned.yaml
```

`--freeze` сохранит fingerprints в `reports/v2_freeze.json`. **Test допускается лишь один раз** для выбранного hold-out; файл `reports/v2_freeze.test-access.json` нельзя удалять для повторного «независимого» тестирования. Если нужны новые веса или новый датасет — нужна корректная новая схема экспериментального разделения, а не обход защиты.

При tuning исходный `scripts/tune_weights.py` может запросить дополнительные разметки для ещё не встречавшихся top-10: заранее сформированного пула не всегда достаточно для *всех* комбинаций весов. Это ограничение не устраняется автоматически обновлением датасета.

## 5. Важно: резервные копии, версии и Git

- `data/benchmarks/` добавляется в `.gitignore` сознательно, потому что содержит большой набор артефактов и данные экспериментов. Для командного обмена архивируйте каждую версию вместе с `manifest.json` и SHA256; можно использовать GitHub Releases или DVC. **Не полагайтесь на игнорируемую локальную папку как на единственную резервную копию**.
- `seal` обновляет манифест после изменений только в `judgements.csv`/`adjudication.csv`; любые другие файлы требуют **новую версию**.
- Если новые POI получают другие `poi_id`, они считаются новыми: старая разметка не переносится.
- Код извлечения признаков и метрик тоже должен быть закреплён коммитом Git; snapshot хранит файлы данных и конфигов, но не всю программную среду.
- Некоторые изменения рабочего CSV оставят старый `data/final/manifest.json` и `reports/quality_report.json` неактуальными. Не меняйте SHA там вручную и не считайте прежний quality-gate отчёт проверкой нового CSV. После завершения проекта стоит интегрировать проверки в ingestion pipeline.

## 6. Из чего состоит пакет

- `scripts/prepare_adjudication.py` — самодостаточная форма по конфликтам.
- `docs/research/adjudication-template.html` — чистый HTML/CSS/JS (офлайн, без сервера).
- `scripts/import_adjudication.py` — контролируемое слияние экспортов с бэкапом.
- `scripts/dataset_update.py` — `baseline`, `diff`, `upgrade`, `audit`, `seal`.
- `scripts/validate_dataset.py` — лёгкая проверка Pydantic-схемы, полноты и географических ограничений.
- `scripts/enable_snapshot_taxonomy.py` — одноразовый совместимый патч существующего бенчмарка.
- `scripts/run_snapshot_benchmark.py` — короткий запуск dev/freeze/test на одной версии.

Все пути и команды предназначены для PowerShell Windows
