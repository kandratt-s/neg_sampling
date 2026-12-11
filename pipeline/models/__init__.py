"""Рекомендательные модели пайплайна."""

from .als import ALS
from .base import ModelInterface
from .item_knn import ItemKNN
from .popularity import Popularity


MODELS = {model.NAME: model for model in (ALS, ItemKNN, Popularity)}

__all__ = ("MODELS", "ALS", "ItemKNN", "ModelInterface", "Popularity")
