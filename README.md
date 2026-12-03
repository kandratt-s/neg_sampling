# Подготовка Amazon Reviews 2023

Активируйте окружение с зависимостями из `requirements.txt` и запускайте команды из корня проекта.

```bash
python3 main.py
python3 main.py configs/datasets/books.toml
python3 main.py configs/datasets/books.toml configs/models/als.toml --validation-start 1640995200000 --test-start 1672531200000
.venv/bin/python -B -m unittest discover -s tests -q
```

Первая команда готовит входы всех моделей для подбора параметров на Books, Beauty и Toys. Вторая ограничивает подготовку датасетом Books. Третья выбирает только ALS для Books и явно задаёт обе границы в Unix-миллисекундах. Можно передать несколько TOML каждого вида. Для вида, пропущенного в команде, оркестратор берёт все конфиги этого вида. Из другого рабочего каталога укажите путь к `main.py` и абсолютные пути к явно выбранным TOML.

Явные `--validation-start` и `--test-start` (в Python `validation_start` и `test_start`) имеют приоритет над `preparation.validation_start` и `preparation.test_start`. `--timestamp` и `timestamp` также задают начало test. Если передать оба имени начала test, их значения должны совпадать. Требуется `validation_start < test_start`. Даты в TOML содержат часовой пояс. Для границ за пределами календарного диапазона TOML хранит целое число в Unix-миллисекундах.

## Временное разбиение

| Часть | События |
| --- | --- |
| `train.parquet` | `timestamp < validation_start` |
| `validation.parquet` | `validation_start <= timestamp < test_start` |
| `test.parquet` | `timestamp >= test_start` |

Каждый файл сохраняет поля `user_id, item_id, rating, timestamp`, где `item_id` соответствует `parent_asin`. Split фильтрует только по времени, поэтому низкие оценки, повторные строки и ID, впервые появившиеся в поздних частях, сохраняются.

Рабочая дата начала validation для всех трёх категорий — **2022-01-01 00:00 UTC**. Начало test остаётся **2023-01-01 00:00 UTC**. Годовое окно даёт от 1,67 до 3,68 млн событий validation и сохраняет в train от 83,4% до 94,2% событий до test. Покрытие показывает, какая доля уникальных ID из validation уже встречалась в train. В подсчёте покрытия участвовали все оценки до начала test.

| Датасет | Train | Validation | Test | Validation от событий до test | Пользователи validation, встречавшиеся в train | Товары validation, встречавшиеся в train |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Books | 27 156 698 | 1 667 582 | 651 169 | 5,8% | 48,1% | 55,1% |
| Beauty | 18 550 013 | 3 684 481 | 1 676 896 | 16,6% | 39,6% | 60,7% |
| Toys | 13 315 224 | 2 046 193 | 898 989 | 13,3% | 35,4% | 58,5% |

Размеры рассчитаны по локальным `events.parquet`. Для выбора рабочего окна использованы объём и покрытие до test. Окончательная дата для курсовой открыта.

## Модельные входы

Входы моделей строятся только по train. Каждая модель получает собственные `users.parquet` и `items.parquet` с индексами от нуля в лексикографическом порядке по всем ID из train. Пара вносит один вклад, если хотя бы одна её оценка в train достигает `min_rating`. Явный `--min-rating` или `min_rating` заменяет `preparation.min_rating`. ALS использует бинарный вес 1 типа `float32`. При отсутствии положительных пар матрицы сохраняют оси train, а популярность равна нулю. При пустом train матрицы имеют размер 0 × 0, таблица популярности и словари пусты.

| Этап | Результат относительно `Amazon-Reviews-2023/` |
| --- | --- |
| Download | `raw/review_categories/`, `raw/meta_categories/`, `raw/verified.json` |
| Transform | `transform/by-dataset/<датасет>/events.parquet` |
| Split | `split/by-dataset/<датасет>/{train,validation,test}.parquet` |
| Popularity | `model_inputs/popularity/train/by-dataset/<датасет>/popularity.parquet` |
| Item-KNN | `model_inputs/item_knn/train/by-dataset/<датасет>/item_users.npz` (товары × пользователи) |
| ALS | `model_inputs/als/train/by-dataset/<датасет>/user_items.npz` (пользователи × товары) |

Ссылки `by-dataset` указывают на завершённые комплекты. Манифест split содержит обе временные границы, а манифест модельного входа фиксирует версию его train. Если опубликовано старое двухчастное разбиение, повторите этап split. Запись «пропуск» означает, что этап сверил манифест и признаки файлов и использовал кэш.

### Отдельные этапы

Каждый этап можно вызвать напрямую или как модуль. Если вход не передан явно, этап split берёт опубликованный transform, а этап модели берёт последний опубликованный трёхчастный split.

```bash
python3 pipeline/download.py configs/datasets/books.toml
python3 pipeline/transform.py configs/datasets/books.toml
python3 -m pipeline.split configs/datasets/books.toml
python3 pipeline/als.py configs/datasets/books.toml
python3 pipeline/als.py configs/datasets/books.toml --train /path/to/train.parquet
```

Те же варианты запуска доступны для `pipeline/item_knn.py` и `pipeline/popularity.py`. Для смены границ сначала запустите split с `--validation-start` и `--test-start`. Transform и split также принимают явные пути через `--raw` и `--events`. При явном `--train` нужен только переданный Parquet. Для внешнего файла за соответствие строк нужному обучающему периоду отвечает вызывающий код.

## Подготовка в Python и ноутбуке

`results.ipynb` показывает три части опубликованного split, модельные файлы и проверяет, совпадает ли версия их входа с опубликованным train.

```python
from pipeline import als, download, item_knn, popularity, split, transform

raw = download.download("books")
events = transform.transform(raw)
holdout = split.split(events, validation_start=1640995200000, test_start=1672531200000)
counts = popularity.prepare(holdout)
knn = item_knn.prepare(holdout)
prepared = als.prepare(holdout, min_rating=4)
stricter = als.prepare(holdout, min_rating=5)  # тот же train, другой порог

print(holdout.validation, counts.data, knn.data, prepared.data)
print(prepared.users, prepared.items)
```

Этапы возвращают пути к файлам конкретной версии, поэтому ранее созданный `Split` остаётся доступным после нового разбиения. Для повторного использования опубликованных событий вызовите `split.split(dataset="books")`. Для готового внешнего train используйте `als.prepare("/path/to/train.parquet", dataset="books")`. Вместо имени можно передать путь к TOML. Вызовы Python публикуют ссылки `by-dataset` по явному `publish=True`.

### Обучение и сохранение настроек

`als_training.ipynb` загружает CSR из `prepared.data`, напрямую вызывает `fit_als(prepared.data, **params)` и показывает пример рекомендаций. Параметры из секции `[datasets.<датасет>.training]` заменяют одноимённые значения из `[training]`. Словарь, переданный в `fit_als`, можно менять в памяти независимо от подготовки входов.

```python
from pipeline.tools.configs import load_model
from pipeline.tools.defaults import save_defaults

model_config = load_model("als")
params = model_config.training_for(holdout.dataset.name) | {"factors": 64}

# Выполните после выбора параметров на validation.
save_defaults(
    holdout.dataset, model_config,
    validation_start=holdout.validation_start, test_start=holdout.test_start,
    min_rating=prepared.min_rating, training=params,
)
```

`save_defaults` записывает границы и порог в TOML датасета, а параметры обучения — в секцию датасета модельного TOML. CLI подхватывает сохранённые настройки подготовки при следующем запуске. Ноутбук читает сохранённые параметры обучения через `training_for`. Если работаете с внешним train, проверьте, что исходники и границы в выбранном TOML воспроизводят этот корпус. Для пробной записи используйте копии обоих TOML.

Ноль в матрице означает отсутствие положительного сигнала. Предпочтение пользователя к такому товару остаётся неизвестным. Финальное переобучение на train + validation и оценка на общем test относятся к следующему этапу эксперимента.
