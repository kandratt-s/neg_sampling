# Негативный сэмплинг в рекомендательных системах

Пайплайн готовит данные Amazon Reviews 2023, обучает Popularity, Item-KNN и ALS и оценивает сохранённые модели. Настроены категории Books, Beauty и Toys.

## Запуск

Запускайте команды из корня проекта в окружении Python 3.12. Зависимости перечислены в [requirements.txt](requirements.txt).

```bash
python3 -m pip install -r requirements.txt
python3 main.py
python3 main.py configs/datasets/books.toml --model als
```

Без аргументов запускаются все настроенные датасеты и все встроенные модели. Пути к TOML ограничивают выбор датасетов. Повторяйте `--model`, чтобы выбрать несколько моделей. Отдельные этапы запускаются как модули, например `python3 -m pipeline.split configs/datasets/books.toml`.

Для отдельных этапов обучения и оценки используйте опубликованные входы и разбиение.

```bash
python3 -m pipeline.train configs/datasets/books.toml --model als
python3 -m pipeline.evaluate configs/datasets/books.toml --model als
```

`pipeline.train --input` принимает локальный файл из комплекта подготовленных входов. `pipeline.evaluate --model-file` принимает конкретный NPZ. Для явного файла передайте один TOML датасета и один флаг `--model`.

По умолчанию модели обучаются на train и оцениваются на validation. После выбора параметров на validation запустите финальное переобучение. `--partition test` строит входы из train + validation, обучает модели и оценивает их на test.

```bash
python3 main.py configs/datasets/books.toml --partition test
```

Этот же флаг доступен в отдельных этапах подготовки модельных входов, обучения и оценки. Для поэтапного запуска с test укажите его на каждом из этих этапов.

Этап `train` выбирает модуль модели по имени и вызывает его `fit`. Подготовку Item-KNN и его обучение можно запустить отдельно.

```bash
python3 -m pipeline.item_knn configs/datasets/books.toml
python3 -m pipeline.train configs/datasets/books.toml --model item_knn
```

## Данные и выходы

`download` проверяет и при необходимости докачивает исходники в `raw/`. `transform` пишет `events.parquet` с полями `user_id`, `item_id`, `rating`, `timestamp`. В сырых отзывах `asin` обозначает конкретный вариант, а `parent_asin` — группу вариантов. Пайплайн записывает в `item_id` групповой ID.

`split` выделяет train до `validation_start`, validation между границами и test от `test_start`. Событие на границе входит в начинающуюся часть. Границы берутся из TOML или задаются в Unix-миллисекундах через `--validation-start` и `--test-start`.

| Модель | Файл | Содержимое |
| --- | --- | --- |
| Popularity | `popularity.parquet` | Число пользователей с положительным сигналом по каждому товару train |
| Item-KNN | `item_users.npz` | CSR, товары × пользователи, `bool` |
| ALS | `user_items.npz` | CSR, пользователи × товары, `float32` |

Входы и словари `users.parquet`, `items.parquet` строятся по обучающему корпусу выбранного режима. Пара даёт один положительный сигнал, если хотя бы одна оценка достигает `min_rating`. Порог берётся из TOML и переопределяется через `--min-rating`. Ноль в матрице означает отсутствие положительного сигнала. Предпочтение пользователя остаётся неизвестным.

Модельный NPZ содержит счётчики Popularity, разреженный граф соседей Item-KNN по косинусной близости или факторы implicit ALS. Файл также хранит версии обучающих данных, фактические параметры и время обучения. Значения по умолчанию заданы в модуле модели. Переопределения для датасета задаются в его TOML в секции `[training.<модель>]`, например `[training.item_knn]`. Для Item-KNN параметры `neighbors` и `num_threads` по умолчанию равны 20 и 4. У Popularity нет параметров обучения.

CLI публикует результаты через ссылки `by-dataset` внутри корня данных. По умолчанию `model.npz` доступен в `trained/<модель>/train/by-dataset/<датасет>/`, а `metrics.json` — в `runs/<модель>/train/by-dataset/<датасет>/`. Для test используется отдельный каталог `train_validation`. Запись «пропуск» означает, что использован проверенный кэш. Во время обучения CLI показывает итерации ALS и поиск соседей Item-KNN. При оценке виден счётчик обработанных пользователей. Для длительного расчёта этап показывает прошедшее время. Сообщения о прогрессе идут в stderr.

### Метрики

Оценка усредняет Recall@K и NDCG@K по пользователям, у которых есть положительная история в обучающем корпусе и хотя бы один подходящий товар в отложенной части. Релевантны известные по обучающему каталогу товары с оценкой от `min_rating`. Любое прежнее взаимодействие пользователя с товаром исключает его из кандидатов. Повторные релевантные пары учитываются один раз.

Coverage@K — доля товаров обучающего каталога, которые хотя бы один раз попали в первые K рекомендаций оценённых пользователей. Товар учитывается один раз независимо от числа показов.

Для каждого пользователя в кандидаты входят все его релевантные товары и до 100 других товаров, выбранных равномерно без повторов. Для всех моделей с одинаковым обучающим корпусом, порогом и seed выборка совпадает. Метрики относятся к этой выборке кандидатов. Значения по умолчанию — K = 3, 5, 10, 15, 20, 25, 30 и seed = 42. Их можно изменить флагами `--k`, `--seed` и `--negative-samples` у оценки или оркестратора. При отсутствии подходящих пользователей JSON содержит число пользователей 0 и значения метрик `null`.

## Графики в ноутбуке

Постройте отчёты с нужными K. Команда оценки использует сохранённые модели.

```bash
python3 -m pipeline.evaluate configs/datasets/beauty.toml
```

```python
from pipeline.evaluate import plot_metrics, plot_model_metrics

figure = plot_metrics()  # или partition="test"
ax = plot_model_metrics("beauty", "item_knn")
# Для собственного отчёта передайте report=metrics_file в plot_model_metrics.
```

В матрице строки соответствуют датасетам, столбцы — моделям. В каждой ячейке три линии по K. Чтобы вывести одну строку, передайте `dataset="beauty"`. Если отчёта нет или в нём отсутствует Coverage@K, ячейка покажет соответствующее сообщение. Для старых JSON с двумя метриками достаточно повторить оценку.

## Python и ноутбуки

```python
from pipeline import als, download, evaluate, split, train, transform

raw = download.download("books")
events = transform.transform(raw)
holdout = split.split(events)
prepared = als.prepare(holdout, min_rating=4)
model_file = train.train(prepared, dataset=holdout.dataset, model="als", factors=32)
metrics_file = evaluate.evaluate(model_file, holdout)
print(metrics_file.read_text())
```

Для готового `events.parquet` по опубликованной ссылке начните с `split.split(dataset="books")`. Готовый `holdout` можно заново передать в `als.prepare` с другим порогом. Python обновляет ссылки публикации по явному `publish=True`.

- [Результаты подготовки](Amazon-Reviews-2023/results.ipynb) — просмотр опубликованных файлов и графики метрик.
- [Обучение ALS](Amazon-Reviews-2023/als_training.ipynb) — обучение с `implicit`, пример рекомендаций и сохранение выбранных настроек в TOML датасета через `SAVE_DEFAULTS`.

Тесты — `python3 -m unittest discover -s tests -q`.
