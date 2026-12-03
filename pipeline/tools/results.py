"""Лёгкие описания файлов и фактически использованных параметров."""

from dataclasses import dataclass, field
from pathlib import Path

from .configs import DatasetConfig, dataset_path, load_dataset


@dataclass(frozen=True)
class Downloaded:
    dataset: DatasetConfig
    reviews: Path
    meta: Path | None
    review_signature: dict = field(repr=False)


@dataclass(frozen=True)
class Events:
    dataset: DatasetConfig
    events: Path


@dataclass(frozen=True)
class Split:
    dataset: DatasetConfig
    train: Path
    validation: Path
    test: Path
    validation_start: int
    test_start: int


@dataclass(frozen=True)
class ModelInput:
    data: Path
    min_rating: int | float

    @property
    def users(self):
        return self.data.with_name("users.parquet")

    @property
    def items(self):
        return self.data.with_name("items.parquet")


def dataset_for(source, dataset):
    """Использовать конфиг предыдущего этапа или явно указанный конфиг."""
    if isinstance(source, (Downloaded, Events, Split)):
        if dataset is not None:
            path = dataset.path if isinstance(dataset, DatasetConfig) else dataset_path(dataset)
            if path != source.dataset.path:
                raise ValueError("Переданный датасет не совпадает с происхождением входа")
        return source.dataset
    if dataset is None:
        raise ValueError("Укажите dataset с именем датасета или путём к TOML")
    return load_dataset(dataset)
