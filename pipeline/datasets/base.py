"""Базовый интерфейс и общие поля датасета."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


class DatasetInterface(ABC):
    @abstractmethod
    def split_boundaries(self) -> tuple[int, int]:
        """Проверить и вернуть обе временные границы."""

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
    validation_start: int | datetime | None = None
    test_start: int | datetime | None = None
    min_rating: int | float = 4
    core_n: int = 1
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

    def split_boundaries(self) -> tuple[int, int]:
        validation = cutoff_ms("validation_start", self.validation_start)
        test = cutoff_ms("test_start", self.test_start)
        if validation >= test:
            raise ValueError("Требуется validation_start < test_start")
        return validation, test

    def rating_threshold(self) -> int | float:
        """Вернуть нижнюю границу положительной оценки."""
        value = self.min_rating
        if type(value) not in (int, float) or not 1 <= value <= 5:
            raise ValueError("min_rating должен быть числом от 1 до 5")
        return int(value) if value % 1 == 0 else value


def cutoff_ms(name: str, value: int | datetime | None) -> int:
    if value is None:
        raise ValueError(f"Укажите {name} у датасета")
    if isinstance(value, datetime):
        if value.utcoffset() is None:
            raise ValueError(f"{name}: дата должна содержать часовой пояс")
        value = (value - EPOCH) // timedelta(milliseconds=1)
    if type(value) is not int or not -(2**63) <= value < 2**63:
        raise ValueError(f"{name}: ожидается целое время Unix в миллисекундах (Int64)")
    return value
