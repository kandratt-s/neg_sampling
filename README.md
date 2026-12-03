# Негативный сэмплинг в рекомендательных системах

Текущий этап проекта — подготовка входов Popularity, Item-KNN и ALS на Amazon Reviews 2023. Настроены категории Books, Beauty и Toys.

## Запуск

Запускайте команды из корня проекта в окружении Python 3.12. Зависимости перечислены в [requirements.txt](requirements.txt).

```bash
python3 -m pip install -r requirements.txt
python3 main.py
python3 main.py configs/datasets/books.toml configs/models/als.toml
```

Без аргументов запускаются все настроенные датасеты и модели. Пути к TOML ограничивают выбор. Отдельные этапы запускаются как модули, например `python3 -m pipeline.split configs/datasets/books.toml`.

## Данные и выходы

`download` проверяет и при необходимости докачивает исходники в `raw/`. `transform` пишет `events.parquet` с полями `user_id`, `item_id`, `rating`, `timestamp`. В сырых отзывах `asin` обозначает конкретный вариант, а `parent_asin` — группу вариантов. Пайплайн записывает в `item_id` групповой ID.

`split` выделяет train до `validation_start`, validation между границами и test от `test_start`. Событие на границе входит в начинающуюся часть. Границы берутся из TOML или задаются в Unix-миллисекундах через `--validation-start` и `--test-start`.

| Модель | Файл | Содержимое |
| --- | --- | --- |
| Popularity | `popularity.parquet` | Число пользователей с положительным сигналом по каждому товару train |
| Item-KNN | `item_users.npz` | CSR, товары × пользователи, `bool` |
| ALS | `user_items.npz` | CSR, пользователи × товары, `float32` |

Все входы и словари `users.parquet`, `items.parquet` строятся только по train. Пара даёт один положительный сигнал, если хотя бы одна оценка достигает `min_rating`. Порог берётся из TOML и переопределяется через `--min-rating`. Ноль в матрице означает отсутствие положительного сигнала. Предпочтение пользователя остаётся неизвестным.

CLI публикует результаты через ссылки `by-dataset` внутри корня данных. Запись «пропуск» означает, что использован проверенный кэш.

## Python и ноутбуки

```python
from pipeline import als, download, split, transform

raw = download.download("books")
events = transform.transform(raw)
holdout = split.split(events)
prepared = als.prepare(holdout, min_rating=4)
print(prepared.data, prepared.users, prepared.items)
```

Для готового `events.parquet` по опубликованной ссылке начните с `split.split(dataset="books")`. Готовый `holdout` можно заново передать в `als.prepare` с другим порогом. Python обновляет ссылки публикации по явному `publish=True`.

- [Результаты подготовки](Amazon-Reviews-2023/results.ipynb) — просмотр опубликованных файлов и проверка их версий.
- [Обучение ALS](Amazon-Reviews-2023/als_training.ipynb) — обучение с `implicit`, пример рекомендаций и сохранение выбранных настроек в TOML через `SAVE_DEFAULTS`.

Тесты — `python3 -m unittest discover -s tests -q`.
