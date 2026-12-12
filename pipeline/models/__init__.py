"""Рекомендательные модели пайплайна."""

from collections.abc import Iterable

from .als import ALS
from .base import ModelInterface
from .item_knn import ItemKNN
from .popularity import Popularity


MODELS = {model.NAME: model for model in (ALS, ItemKNN, Popularity)}

__all__ = ("MODELS", "select_models", "ALS", "ItemKNN", "ModelInterface", "Popularity")


def select_models(names: Iterable[str]) -> tuple[str, ...]:
    """Сохранить порядок выбранных моделей и исключить повторы."""
    selected = tuple(dict.fromkeys(names))
    if not selected or set(selected) - MODELS.keys():
        raise ValueError(f"Выберите модели из {tuple(MODELS)}")
    return selected
