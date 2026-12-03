"""Конфиги датасетов, моделей и правила разрешения параметров."""

import os
import tomllib
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .files import locked_directory


CONFIGS = Path(__file__).resolve().parents[2] / "configs"
MODELS = ("als", "item_knn", "popularity")
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


@dataclass(frozen=True)
class DatasetConfig:
    path: Path
    root: Path
    options: dict = field(repr=False)

    @property
    def name(self):
        return self.path.stem


@dataclass(frozen=True)
class ModelConfig:
    path: Path
    name: str
    options: dict = field(repr=False)

    def training_for(self, dataset):
        common = table(self.options, "training", self.path)
        datasets = table(self.options, "datasets", self.path)
        overrides = table(table(datasets, dataset, self.path), "training", self.path)
        return deepcopy({**common, **overrides})


@contextmanager
def config_locks(paths, *, exclusive=False):
    """Брать блокировки каталогов в одном порядке, в том числе при замене файлов."""
    with ExitStack() as stack:
        for directory in sorted({path.parent for path in paths}):
            stack.enter_context(locked_directory(directory, exclusive=exclusive))
        yield


def read_toml(path):
    with path.open("rb") as stream:
        return tomllib.load(stream)


def dataset_path(dataset):
    if isinstance(dataset, str) and not Path(dataset).suffix and os.sep not in dataset:
        return CONFIGS / "datasets" / f"{dataset}.toml"
    return Path(dataset).resolve()


def model_path(model):
    if isinstance(model, str) and model in MODELS:
        return CONFIGS / "models" / f"{model}.toml"
    return Path(model).resolve()


def parse_dataset(path, options):
    if "reviews" not in options or not isinstance(options.get("root"), str):
        raise ValueError(f"{path}: укажите root и секцию reviews в TOML датасета")
    return DatasetConfig(path, (path.parent / options["root"]).resolve(), options)


def parse_model(path, options):
    name = options.get("model")
    if name not in MODELS:
        raise ValueError(f"{path}: model должен быть одним из {', '.join(MODELS)}")
    return ModelConfig(path, name, options)


def load_dataset(dataset):
    if isinstance(dataset, DatasetConfig):
        return dataset
    path = dataset_path(dataset)
    return parse_dataset(path, read_toml(path))


def load_model(model):
    if isinstance(model, ModelConfig):
        return model
    path = model_path(model)
    return parse_model(path, read_toml(path))


def table(config, name, path=None):
    value = config.get(name, {})
    if not isinstance(value, dict):
        prefix = f"{path}: " if path is not None else ""
        raise ValueError(f"{prefix}{name} должна быть таблицей TOML")
    return value


def cutoff_ms(config, name, override=None):
    value = override
    if value is None:
        value = table(config, "preparation").get(name)
        if value is None:
            raise ValueError(f"Укажите {name} или preparation.{name} в TOML датасета")
        if isinstance(value, datetime):
            if value.utcoffset() is None:
                raise ValueError(f"preparation.{name}: дата должна содержать часовой пояс")
            value = (value - EPOCH) // timedelta(milliseconds=1)
    if type(value) is not int or not -(2**63) <= value < 2**63:
        raise ValueError(f"{name}: ожидается целое время Unix в миллисекундах (Int64)")
    return value


def split_boundaries(config, *, validation_start=None, test_start=None, timestamp=None):
    if timestamp is not None:
        timestamp = cutoff_ms({}, "timestamp", timestamp)
        if test_start is not None and cutoff_ms({}, "test_start", test_start) != timestamp:
            raise ValueError("test_start и timestamp задают разные границы test")
        test_start = timestamp
    validation_start = cutoff_ms(config, "validation_start", validation_start)
    test_start = cutoff_ms(config, "test_start", test_start)
    if validation_start >= test_start:
        raise ValueError("Требуется validation_start < test_start")
    return validation_start, test_start


def cutoff_toml(timestamp):
    try:
        return EPOCH + timedelta(milliseconds=timestamp)
    except OverflowError:
        return timestamp


def rating_threshold(config, min_rating=None):
    if min_rating is None:
        min_rating = table(config, "preparation").get("min_rating")
        if min_rating is None:
            raise ValueError("Укажите min_rating или preparation.min_rating в TOML датасета")
    if type(min_rating) not in (int, float) or not 1 <= min_rating <= 5:
        raise ValueError("min_rating должен быть числом от 1 до 5")
    return int(min_rating) if min_rating % 1 == 0 else min_rating
