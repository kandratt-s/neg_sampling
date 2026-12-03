"""Независимые этапы подготовки и сохранение выбранного рецепта."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from pipeline import als as als_stage
from pipeline import download as download_stage
from pipeline import item_knn as item_knn_stage
from pipeline import popularity as popularity_stage
from pipeline import split as split_stage
from pipeline import transform as transform_stage
from pipeline.tools.configs import cutoff_ms, load_dataset, load_model, rating_threshold
from pipeline.tools.defaults import save_defaults
from pipeline.tools.results import Downloaded, Events, ExperimentRecipe, ModelInput, Split, TrainingRun


def download(dataset):
    """Проверить или скачать исходники по имени датасета или пути к TOML."""
    config = load_dataset(dataset)
    reviews, meta, signature = download_stage.download_dataset(config.root, config.options)
    return Downloaded(config, reviews, meta, signature)


def _dataset_for(source, dataset):
    if dataset is None:
        if isinstance(source, (Downloaded, Events, Split)):
            return source.dataset
        raise ValueError("Для локального файла укажите dataset с именем датасета или путём к TOML")
    config = load_dataset(dataset)
    if isinstance(source, (Downloaded, Events, Split)):
        if config.path != source.dataset.path:
            raise ValueError("Переданный датасет не совпадает с происхождением входа")
        return source.dataset
    return config


def transform(source, *, dataset=None, publish=False):
    """Сохранить отзывы из Downloaded или локального JSONL как Parquet событий."""
    config = _dataset_for(source, dataset)
    verified = isinstance(source, Downloaded)
    raw = source.reviews if verified else Path(source)
    signature = source.review_signature if verified else None
    folder = transform_stage.build_events(config, raw, publish=publish, expected_signature=signature)
    return Events(config, folder / "events.parquet", from_dataset=verified)


def split(source, *, dataset=None, timestamp=None, publish=False):
    """Разбить Events или локальный Parquet событий по границе в Unix-миллисекундах."""
    config = _dataset_for(source, dataset)
    timestamp = cutoff_ms(config.options, timestamp)
    events = source.events if isinstance(source, Events) else Path(source)
    folder = split_stage.build_split(config, events, timestamp, publish=publish)
    from_dataset = isinstance(source, Events) and source.from_dataset
    return Split(config, folder / "train.parquet", folder / "test.parquet", timestamp, from_dataset)


def _model_input(source, dataset, min_rating, model_config, publish, *, name, stage):
    config = _dataset_for(source, dataset)
    settings = load_model(name if model_config is None else model_config)
    if settings.name != name:
        raise ValueError(f"{settings.path}: ожидается TOML модели {name}")
    threshold = rating_threshold(config.options, min_rating)
    train_path = (source.train if isinstance(source, Split) else Path(source)).resolve()
    timestamp = source.timestamp if isinstance(source, Split) else None
    recipe = ExperimentRecipe(config, name, settings.path, timestamp, threshold,
                              settings.training_for(config.name))
    folder = stage.build_input(config, train_path, threshold, publish=publish)
    return ModelInput(source if isinstance(source, Split) else train_path,
                      folder / stage.OUTPUT, folder / "users.parquet", folder / "items.parquet", recipe)


def popularity(source, *, dataset=None, min_rating=None, model_config=None, publish=False):
    """Подсчитать популярность по Split или локальному train."""
    return _model_input(source, dataset, min_rating, model_config, publish,
                        name="popularity", stage=popularity_stage)


def item_knn(source, *, dataset=None, min_rating=None, model_config=None, publish=False):
    """Подготовить бинарную CSR-матрицу товары × пользователи."""
    return _model_input(source, dataset, min_rating, model_config, publish, name="item_knn", stage=item_knn_stage)


def als(source, *, dataset=None, min_rating=None, model_config=None, publish=False):
    """Подготовить CSR-матрицу пользователи × товары."""
    return _model_input(source, dataset, min_rating, model_config, publish, name="als", stage=als_stage)


def train(prepared, trainer, /, **overrides):
    """Вызвать переданный тренер с его параметрами и сохранить использованный рецепт."""
    if not isinstance(prepared, ModelInput):
        raise TypeError("Для вызова тренера нужен результат подготовки входа модели")
    params = deepcopy({**prepared.recipe.training, **overrides})
    result = trainer(prepared, **deepcopy(params))
    return TrainingRun(prepared, replace(prepared.recipe, training=params), result)
