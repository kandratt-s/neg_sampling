"""Конфиги датасетов, моделей и правила разрешения параметров."""

import os
import tomllib
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Self

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


@dataclass(frozen=True)
class DatasetConfig:
    path: Path
    root: Path
    options: dict[str, Any] = field(repr=False)

    @property
    def name(self: Self) -> str:
        """Вернуть имя датасета из имени TOML-файла."""
        return self.path.stem

    def training_for(self: Self, model: str) -> dict[str, Any]:
        """Вернуть независимую копию параметров модели для этого датасета."""
        training = table(self.options, "training", self.path)
        return deepcopy(table(training, model, self.path))


DatasetRef = DatasetConfig | Path | str


def read_toml(path: Path) -> dict[str, Any]:
    """Прочитать TOML-файл в словарь."""
    with path.open("rb") as stream:
        return tomllib.load(stream)


def dataset_path(dataset: DatasetRef) -> Path:
    """Разрешить имя датасета, путь к TOML или ранее загруженный конфиг."""
    if isinstance(dataset, DatasetConfig):
        return dataset.path
    if isinstance(dataset, str) and not Path(dataset).suffix and os.sep not in dataset:
        return CONFIGS / "datasets" / f"{dataset}.toml"
    return Path(dataset).resolve()


def parse_dataset(path: Path, options: dict[str, Any]) -> DatasetConfig:
    """Проверить обязательные поля и разрешить корень данных относительно TOML."""
    if "reviews" not in options or not isinstance(options.get("root"), str):
        raise ValueError(f"{path}: укажите root и секцию reviews в TOML датасета")
    return DatasetConfig(path, (path.parent / options["root"]).resolve(), options)


def load_dataset(dataset: DatasetRef | None, *, upstream: DatasetConfig | None = None) -> DatasetConfig:
    """Загрузить конфиг или взять его из входного артефакта, проверив совпадение путей."""
    if upstream is not None:
        if dataset is not None and dataset_path(dataset) != upstream.path:
            raise ValueError("Переданный датасет не совпадает с происхождением входа")
        return upstream
    if dataset is None:
        raise ValueError("Укажите dataset с именем датасета или путём к TOML")
    if isinstance(dataset, DatasetConfig):
        return dataset
    path = dataset_path(dataset)
    return parse_dataset(path, read_toml(path))


def table(config: Mapping[str, Any], name: str, path: Path | None = None) -> dict[str, Any]:
    """Взять именованную таблицу TOML. Для отсутствующей вернуть пустой словарь."""
    value = config.get(name, {})
    if not isinstance(value, dict):
        prefix = f"{path}: " if path is not None else ""
        raise ValueError(f"{prefix}{name} должна быть таблицей TOML")
    return value


def cutoff_ms(config: Mapping[str, Any], name: str, override: int | None = None) -> int:
    """Разрешить временную границу в Unix-миллисекундах. Дата в TOML должна содержать часовой пояс."""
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


def split_boundaries(
    config: Mapping[str, Any], *, validation_start: int | None = None, test_start: int | None = None,
    timestamp: int | None = None,
) -> tuple[int, int]:
    """Вернуть границы validation и test по порядку. timestamp — прежнее имя начала test."""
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


def rating_threshold(config: Mapping[str, Any], min_rating: int | float | None = None) -> int | float:
    """Проверить порог положительной оценки из аргумента или секции preparation."""
    if min_rating is None:
        min_rating = table(config, "preparation").get("min_rating")
        if min_rating is None:
            raise ValueError("Укажите min_rating или preparation.min_rating в TOML датасета")
    if type(min_rating) not in (int, float) or not 1 <= min_rating <= 5:
        raise ValueError("min_rating должен быть числом от 1 до 5")
    return int(min_rating) if min_rating % 1 == 0 else min_rating
