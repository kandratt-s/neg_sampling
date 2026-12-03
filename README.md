# Подготовка Amazon Reviews 2023

Активируйте окружение с зависимостями из `requirements.txt` и запускайте команды из корня проекта.

```bash
python3 main.py
python3 main.py configs/datasets/books.toml configs/models/als.toml --timestamp 1672531200000
.venv/bin/python -B -m unittest discover -s tests -q
```

Первая команда готовит все модели для Books, Beauty и Toys. Вторая готовит только ALS для Books. Можно передать несколько TOML каждого вида. Если конфиги одного вида не указаны, оркестратор берёт все конфиги этого вида. `--timestamp` задаёт начало test в Unix-миллисекундах. По умолчанию используется `preparation.test_start` из TOML датасета.

Каждый этап можно вызвать напрямую, например `python3 pipeline/download.py configs/datasets/books.toml`, или как модуль, например `python3 -m pipeline.split configs/datasets/books.toml`. Следующие этапы берут уже опубликованные входы выбранного датасета. При самостоятельном запуске модели используется последний успешно опубликованный split. Чтобы сменить границу для такого запуска, сначала передайте `--timestamp` этапу split.

| Этап | Результат относительно `Amazon-Reviews-2023/` |
| --- | --- |
| Download | `raw/review_categories/`, `raw/meta_categories/`, `raw/verified.json` |
| Transform | `transform/by-dataset/<датасет>/events.parquet` |
| Split | `split/by-dataset/<датасет>/{train,test}.parquet` |
| Popularity | `model_inputs/popularity/by-dataset/<датасет>/popularity.parquet` |
| Item-KNN | `model_inputs/item_knn/by-dataset/<датасет>/item_users.npz` |
| ALS | `model_inputs/als/by-dataset/<датасет>/user_items.npz` |

В train входят все события до границы, в test — все события от границы включительно. Оба файла сохраняют оценки, время, исходный ID пользователя, `parent_asin` как `item_id` и повторы. Каждая модель получает собственные `users.parquet` и `items.parquet` с индексами от нуля в лексикографическом порядке по всем ID из train. Пара вносит один вклад, если хотя бы одна её оценка в train достигает `min_rating`. ALS использует вес 1 типа `float32`. При отсутствии положительных пар у матриц остаются полные оси из train, а популярность равна нулю. При пустом train матрицы имеют размер 0 × 0, таблица популярности и словари пусты.

Ссылки `by-dataset` указывают на завершённые комплекты. При повторном запуске запись «пропуск» означает, что этап сверил манифест и признаки файлов. При первом запуске загрузчик переносит подтверждённые записи из старого `raw/verified.jsonl`, если новый журнал ещё отсутствует. Тесты запускают CLI в отдельной копии на малых источниках и сверяют результаты с независимым подсчётом по первым 20 000 отзывов каждой доступной локальной категории.
