"""Контракт трёх рекомендателей."""

from abc import ABC, abstractmethod
from typing import ClassVar, Self

import numpy as np

from pipeline.tools.model_inputs import Fold


class ModelInterface(ABC):
    NAME: ClassVar[str]
    DENSE_SCORES: ClassVar[bool] = False
    RANKING_THREADS: ClassVar[int] = 1

    @staticmethod
    @abstractmethod
    def prepare(fold: Fold):
        """Получить вход модели из положительных пар обучающего окна."""

    @abstractmethod
    def fit(self, values, /, report=None) -> Self:
        """Обучить модель на подготовленном входе."""

    @abstractmethod
    def rank(self, users, seen, positive, k):
        """Вернуть топ-K по пользователям с исключением всей истории."""

    @abstractmethod
    def matches_shape(self, users: int, items: int) -> bool:
        """Проверить размерности обученного состояния перед ранжированием."""

    @abstractmethod
    def state_dict(self) -> dict[str, np.ndarray]:
        """Вернуть массивы для записи в NPZ."""

    @abstractmethod
    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        """Восстановить состояние без переобучения."""
