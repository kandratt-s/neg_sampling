# Подготовка Amazon Reviews 2023

Активируйте окружение с зависимостями из `requirements.txt` и запускайте команды из корня проекта.

```bash
python3 main.py
python3 main.py configs/datasets/books.toml --mode final
python3 main.py configs/datasets/books.toml configs/models/als.toml --validation-start 1640995200000 --test-start 1672531200000
.venv/bin/python -B -m unittest discover -s tests -q
```

Первая команда готовит входы всех моделей для подбора параметров на Books, Beauty и Toys. Вторая готовит входы всех моделей для финального переобучения на Books. Третья выбирает только ALS для Books и явно задаёт обе границы в Unix-миллисекундах. Можно передать несколько TOML каждого вида. Для вида, пропущенного в команде, оркестратор берёт все конфиги этого вида. Из другого рабочего каталога укажите путь к `main.py` и абсолютные пути к явно выбранным TOML.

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

По умолчанию `--mode train` строит входы только по train. `--mode final` строит их по train и validation вместе. В каждом режиме модель получает собственные `users.parquet` и `items.parquet` с индексами от нуля в лексикографическом порядке по всем ID из выбранного корпуса. Пара вносит один вклад, если хотя бы одна её оценка в этом корпусе достигает `min_rating`. Явный `--min-rating` или `min_rating` заменяет `preparation.min_rating`. ALS использует бинарный вес 1 типа `float32`. При отсутствии положительных пар матрицы сохраняют оси выбранного корпуса, а популярность равна нулю. При пустом корпусе матрицы имеют размер 0 × 0, таблица популярности и словари пусты. Ни один режим подготовки не читает test.

| Этап | Результат относительно `Amazon-Reviews-2023/` |
| --- | --- |
| Download | `raw/review_categories/`, `raw/meta_categories/`, `raw/verified.json` |
| Transform | `transform/by-dataset/<датасет>/events.parquet` |
| Split | `split/by-dataset/<датасет>/{train,validation,test}.parquet` |
| Popularity | `model_inputs/popularity/<режим>/by-dataset/<датасет>/popularity.parquet` |
| Item-KNN | `model_inputs/item_knn/<режим>/by-dataset/<датасет>/item_users.npz` (товары × пользователи) |
| ALS | `model_inputs/als/<режим>/by-dataset/<датасет>/user_items.npz` (пользователи × товары) |

Ссылки `by-dataset` указывают на завершённые комплекты. Новый split публикуется по прежнему пути и содержит обе границы в манифесте. Модельный манифест фиксирует режим и версии фактических входов. У каждого режима свой каталог и своя ссылка. После обновления кода запустите split заново, чтобы заменить опубликованное двухчастное разбиение. Модельные входы старого формата остаются в прежних каталогах без сегмента режима. Запись «пропуск» означает, что этап сверил манифест и признаки файлов и использовал кэш.

### Отдельные этапы

Каждый этап можно вызвать напрямую или как модуль. Если вход не передан явно, этап split берёт опубликованный transform, а этап модели берёт последний опубликованный трёхчастный split.

```bash
python3 pipeline/download.py configs/datasets/books.toml
python3 pipeline/transform.py configs/datasets/books.toml
python3 -m pipeline.split configs/datasets/books.toml
python3 pipeline/als.py configs/datasets/books.toml --mode train
python3 pipeline/als.py configs/datasets/books.toml --mode final
python3 pipeline/als.py configs/datasets/books.toml --train /path/to/train.parquet
```

Те же варианты запуска доступны для `pipeline/item_knn.py` и `pipeline/popularity.py`. Для смены границ сначала запустите split с `--validation-start` и `--test-start`. Transform и split также принимают явные пути через `--raw` и `--events`. При явном `--train` нужен только переданный Parquet. Для внешнего файла за соответствие строк нужному обучающему периоду отвечает вызывающий код. Запуск отдельного этапа модели с `--mode final` берёт train и validation из опубликованного split.

## Подготовка в Python и ноутбуке

`results.ipynb` показывает три части опубликованного split, модельные файлы и соответствие их версий выбранному корпусу. Установите в ноутбуке `MODE = "train"` или `MODE = "final"`.

```python
import polars as pl

from pipeline.api import als, download, item_knn, popularity, save_defaults, split, transform

events = transform(download("books"))
holdout = split(events, validation_start=1640995200000, test_start=1672531200000)
tuning = [prepare(holdout) for prepare in (popularity, item_knn, als)]
final = [prepare(holdout, mode="final") for prepare in (popularity, item_knn, als)]

print(pl.scan_parquet(holdout.validation).head(5).collect())
print(tuning[-1].matrix, tuning[-1].users, tuning[-1].items)
print(final[-1].training_files, final[-1].recipe.input_versions)
print(save_defaults(tuning[-1]))
```

Вместо имени датасета API принимает путь к TOML. Все этапы возвращают пути к файлам конкретной версии, поэтому ранее созданный `Split` остаётся доступным после нового разбиения. Путь к основному выходу модели доступен через `.data`, к CSR также через `.matrix`. Самостоятельный вызов `als("/path/to/train.parquet", dataset="books")` читает переданный train, в том числе при недоступных raw, validation и test.

`save_defaults` сохраняет обе границы и порог в TOML датасета. Затем CLI в новом процессе использует эти значения. Для воспроизведения финального входа по сохранённым границам укажите `--mode final` явно. Для сохранения рецепта из внешнего train передайте явный `ExperimentRecipe`. Например, `save_defaults(dataclasses.replace(local.recipe, validation_start=known_validation, timestamp=known_test))` уместен, если указанные в TOML исходники и обе границы воспроизводят внешний train.

### Следующий этап эксперимента

Сначала обучите ALS, Item-KNN и Popularity на train и выберите параметры на validation. Затем зафиксируйте их и переобучите все три модели на train + validation. Итоговую оценку проведите на общем test с одинаковыми пользователями, кандидатами и фильтрами. Реализация тренеров, метрик и негативного сэмплинга запланирована отдельно. Ноль в матрице означает отсутствие положительного сигнала и сам по себе ничего не говорит о предпочтении пользователя.

Параметры будущего тренера читаются из `[training]` модельного TOML. Параметр из `[datasets.<датасет>.training]` заменяет одноимённый общий параметр целиком. Файл передают через `model_config=...` в Python или указывают среди конфигов CLI.

`train(prepared, trainer, **overrides)` передаёт внешнему тренеру подготовленные файлы и разрешённые параметры. Явные аргументы имеют приоритет. `save_defaults(trained)` сохраняет настройки выбранного запуска в секции его датасета. Результат тренера доступен в `.result`. Веса и метрики сохраняет тренер. Настройки обучения не меняют ключи кэша подготовки.
