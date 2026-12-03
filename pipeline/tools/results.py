"""Лёгкие описания файлов и фактически использованных параметров."""

from dataclasses import dataclass, field
from pathlib import Path

from .configs import DatasetConfig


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
    from_dataset: bool


@dataclass(frozen=True)
class Split:
    dataset: DatasetConfig
    train: Path
    validation: Path
    test: Path
    validation_start: int
    test_start: int
    from_dataset: bool

    @property
    def timestamp(self):
        return self.test_start


@dataclass(frozen=True)
class ExperimentRecipe:
    dataset: DatasetConfig
    model: str
    model_config: Path
    timestamp: int | None
    min_rating: int | float
    training: dict = field(default_factory=dict)
    validation_start: int | None = None
    mode: str = "train"
    input_versions: dict = field(default_factory=dict)

    @property
    def test_start(self):
        return self.timestamp


@dataclass(frozen=True)
class ModelInput:
    source: Split | Path
    data: Path
    users: Path
    items: Path
    recipe: ExperimentRecipe
    training_files: tuple[Path, ...]

    @property
    def train(self):
        return self.training_files[0]

    @property
    def matrix(self):
        return self.data if self.recipe.model in ("als", "item_knn") else None

    @property
    def min_rating(self):
        return self.recipe.min_rating


@dataclass(frozen=True)
class TrainingRun:
    prepared: ModelInput
    recipe: ExperimentRecipe
    result: object
