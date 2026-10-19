# Источники данных

Дата получения текущего snapshot: 17 сентября 2026 года. Точное время и SHA256 — в dataset manifest.

| Источник | Лицензия | Используемые поля | Атрибуция |
|---|---|---|---|
| [OpenStreetMap / Overpass](https://www.openstreetmap.org/copyright) | ODbL 1.0 | ID, тип, названия, координаты/центры, категории, теги, описание, часы, сайт, wheelchair, fee, operator, Wikidata/Wikipedia reference, version/timestamp | © OpenStreetMap contributors; ссылка на copyright/ODbL; требования ODbL к распространяемой производной базе сохраняются |
| [Wikidata](https://www.wikidata.org/wiki/Wikidata:Licensing) | CC0 для структурированных данных | RU/EN label и description, P856, P18, P373, P31, sitelinks, revision | Источник указан отдельно; CC0 не требует attribution, но provenance сохранён |
| [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) | MIT по model card | Векторные представления текстов | Модель и точная revision записываются в манифесте; upstream license применяется к весам |

OSM-данные и производные выгрузки распространяются с атрибуцией и условиями ODbL; приватность репозитория не отменяет лицензии данных. Код проекта не получает автоматически лицензию ODbL. Отдельная open-source лицензия кода пока не выбрана.

P18 хранится как ссылка/имя изображения. Изображения Wikimedia Commons не скачиваются и не распространяются: лицензия каждого изображения проверяется отдельно при добавлении UI.

Яндекс Карты, 2ГИС и отзывы пользователей не скрапились. Legacy CSV из входного архива сохранён только как исходный материал и не подменяет свежий snapshot. Длительности посещения — category_heuristic_v1, popularity — log1p(sitelinks), completeness — доля заполненных полей. Это производные признаки, не пользовательские рейтинги.
