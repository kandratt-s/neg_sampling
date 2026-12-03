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

## Подготовка в ноутбуке

Запустите Jupyter с окружением проекта. Из корня проекта имя `"books"` найдёт `configs/datasets/books.toml`. API также принимает путь к TOML. Все этапы возвращают пути к файлам конкретной версии и не загружают таблицы или матрицы при передаче результата.

```python
import polars as pl

from pipeline.api import als, download, save_defaults, split, transform

events = transform(download("books"))
early = split(events, timestamp=1672531200000)
later = split(events, timestamp=1685577600000)
a = als(early, min_rating=4)
b = als(later, min_rating=5)

print(pl.scan_parquet(early.train).head(5).collect())
print(pl.scan_parquet(later.test).head(5).collect())
print(a.matrix, a.users, a.items, b.matrix)
# Если матрица помещается в память:
# from scipy.sparse import load_npz
# print(load_npz(a.matrix).shape)

print(save_defaults(a))  # явный выбор A после B
```

Запустите CLI в новом процессе, чтобы прочитать сохранённые значения и опубликовать результат для `results.ipynb`.

```bash
python3 main.py configs/datasets/books.toml configs/models/als.toml
```

Явные `timestamp` и `min_rating` (в CLI `--timestamp` и `--min-rating`) имеют приоритет над `preparation.test_start` и `preparation.min_rating`. Дата в TOML должна содержать часовой пояс. Для границ за пределами календарного диапазона TOML сохраняет целое число в Unix-миллисекундах. Эти настройки датасета общие для его моделей. Из другого рабочего каталога укажите путь к `main.py` и абсолютные пути к явно выбранным TOML. Без явных путей CLI ищет конфиги рядом с самим проектом.

Из одного `Split` можно вызвать `popularity(early)`, `item_knn(early)` и `als(early)`. Доступ к данным дают `.data`, `.users`, `.items`, а для CSR также `.matrix`. Самостоятельный вызов `als("/path/to/train.parquet", dataset="books")` читает переданный train, в том числе при недоступных raw и test. У отдельных CLI есть `--raw`, `--events` и `--train` соответственно. Для сохранения рецепта из внешнего train передайте явный `ExperimentRecipe`. Например, `save_defaults(dataclasses.replace(local.recipe, timestamp=known_boundary))` уместен, если указанные в TOML исходники и заданная граница действительно воспроизводят внешний train.

### Настройки будущего обучения

`als` подготавливает вход. Параметры для тренера читаются из `[training]` конкретного модельного TOML. Параметр из `[datasets.<датасет>.training]` заменяет одноимённый общий параметр целиком. Файл передают через `model_config=...` в Python или указывают среди конфигов CLI. Имя файла произвольное, тип модели задаёт поле `model`.

Когда будет функция обучения, `train(prepared, trainer, **overrides)` передаст ей подготовленные файлы и разрешённые параметры. Явные аргументы имеют приоритет. `save_defaults(trained)` сохранит параметры выбранного запуска в секции её датасета. Например, если ALS для Books получил `factors=64`, значение попадёт в `[datasets.books.training]` своего модельного TOML. Результат тренера доступен в `.result`. Веса и метрики сохраняет сам тренер. Настройки обучения не меняют ключи кэша подготовки.
