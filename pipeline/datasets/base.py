"""Базовый интерфейс и общие поля датасета."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class DatasetInterface(ABC):
    @abstractmethod
    def rating_threshold(self) -> int | float:
        """Проверить и вернуть порог положительной оценки."""


@dataclass(frozen=True)
class SourceFile:
    path: str
    url: str
    size: int
    sha256: str


@dataclass(frozen=True, kw_only=True)
class Dataset(DatasetInterface):
    """Источники и параметры подготовки одного датасета."""

    name: str
    root: Path
    reviews: SourceFile | None = None
    meta: SourceFile | None = None
    min_rating: int | float = 4
    core_n: int = 5
    training: dict[str, dict[str, Any]] = field(default_factory=dict)
    tuning: dict[str, tuple[dict[str, Any], ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name or self.name in (".", "..") or Path(self.name).name != self.name:
            raise ValueError("Недопустимое имя датасета")
        object.__setattr__(self, "root", Path(self.root).resolve())
        if type(self.core_n) is not int or self.core_n < 1:
            raise ValueError("core_n должен быть положительным целым")

    @property
    def folder(self) -> Path:
        return self.root / "artifacts" / self.name

    def rating_threshold(self) -> int | float:
        """Вернуть нижнюю границу положительной оценки."""
        value = self.min_rating
        if type(value) not in (int, float) or not 1 <= value <= 5:
            raise ValueError("min_rating должен быть числом от 1 до 5")
        return int(value) if value % 1 == 0 else value
