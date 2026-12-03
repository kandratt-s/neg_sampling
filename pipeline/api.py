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
from pipeline.tools.configs import load_dataset, load_model, rating_threshold, split_boundaries
from pipeline.tools.defaults import save_defaults
from pipeline.tools.files import read_json
from pipeline.tools.model_inputs import check_mode, local_train_path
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


def split(source, *, dataset=None, validation_start=None, test_start=None, timestamp=None, publish=False):
    """Разбить Events или локальный Parquet событий по двум границам в Unix-миллисекундах."""
    config = _dataset_for(source, dataset)
    bounds = split_boundaries(config.options, validation_start=validation_start,
                              test_start=test_start, timestamp=timestamp)
    events = source.events if isinstance(source, Events) else Path(source)
    folder = split_stage.build_split(config, events, *bounds, publish=publish)
    from_dataset = isinstance(source, Events) and source.from_dataset
    return split_stage.split_result(config, folder, *bounds, from_dataset=from_dataset)


def _model_input(source, dataset, min_rating, model_config, publish, *, name, stage, mode):
    check_mode(mode)
    config = _dataset_for(source, dataset)
    settings = load_model(name if model_config is None else model_config)
    if settings.name != name:
        raise ValueError(f"{settings.path}: ожидается TOML модели {name}")
    threshold = rating_threshold(config.options, min_rating)

    validation_start = test_start = None
    if isinstance(source, Split):
        training_inputs = {"train": source.train}
        if mode == "final":
            training_inputs["validation"] = source.validation
        validation_start, test_start = source.validation_start, source.test_start
    else:
        if mode == "final":
            raise ValueError("Для mode=final нужен трёхчастный Split с train и validation")
        source = local_train_path(Path(source))
        training_inputs = {"train": source}
    folder = stage.build_input(config, training_inputs, threshold, mode=mode, publish=publish)
    versions = read_json(folder / "manifest.json")["recipe"]["inputs"]
    recipe = ExperimentRecipe(config, name, settings.path, test_start, threshold,
                              settings.training_for(config.name), validation_start=validation_start,
                              mode=mode, input_versions=versions)
    return ModelInput(source, folder / stage.OUTPUT, folder / "users.parquet", folder / "items.parquet",
                      recipe, tuple(training_inputs.values()))


def popularity(source, *, dataset=None, mode="train", min_rating=None, model_config=None, publish=False):
    """Подсчитать популярность по выбранному обучающему корпусу."""
    return _model_input(source, dataset, min_rating, model_config, publish,
                        name="popularity", stage=popularity_stage, mode=mode)


def item_knn(source, *, dataset=None, mode="train", min_rating=None, model_config=None, publish=False):
    """Подготовить бинарную CSR-матрицу товары × пользователи."""
    return _model_input(source, dataset, min_rating, model_config, publish,
                        name="item_knn", stage=item_knn_stage, mode=mode)


def als(source, *, dataset=None, mode="train", min_rating=None, model_config=None, publish=False):
    """Подготовить CSR-матрицу пользователи × товары."""
    return _model_input(source, dataset, min_rating, model_config, publish, name="als", stage=als_stage, mode=mode)


def train(prepared, trainer, /, **overrides):
    """Вызвать переданный тренер с его параметрами и сохранить использованный рецепт."""
    if not isinstance(prepared, ModelInput):
        raise TypeError("Для вызова тренера нужен результат подготовки входа модели")
    params = deepcopy({**prepared.recipe.training, **overrides})
    result = trainer(prepared, **deepcopy(params))
    return TrainingRun(prepared, replace(prepared.recipe, training=params), result)
