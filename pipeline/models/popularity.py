"""Ранжирование по числу положительных взаимодействий."""

from dataclasses import dataclass, field
from typing import Self

import numpy as np

from pipeline.ranking import RankedBatch, row_items
from pipeline.tools.model_inputs import Fold
from pipeline.tools.progress import Progress

from .base import ModelInterface


@dataclass(eq=False)
class Popularity(ModelInterface):
    """Ранжирование по числу положительных взаимодействий."""

    NAME = "popularity"

    counts: np.ndarray = field(init=False, repr=False)
    order: np.ndarray = field(init=False, repr=False)

    @staticmethod
    def prepare(fold: Fold):
        return np.bincount(fold.pairs["item_idx"].to_numpy(), minlength=fold.ranking.shape[1]).astype(np.uint32)

    def _set_counts(self, counts: np.ndarray) -> None:
        self.counts = counts
        self.order = np.argsort(-counts.astype(np.int64), kind="stable")

    def fit(self, counts: np.ndarray, report: Progress | None = None) -> Self:
        self._set_counts(counts)
        return self

    def matches_shape(self, users: int, items: int) -> bool:
        return self.counts.shape == (items,)

    def state_dict(self) -> dict[str, np.ndarray]:
        return {"popularity": self.counts}

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        self._set_counts(state["popularity"])

    def rank(self, users, seen, positive, k):
        tops = RankedBatch()
        for row in range(len(users)):
            excluded = row_items(seen, row)
            prefix = self.order[:k + len(excluded)]
            top = prefix[~np.isin(prefix, excluded, assume_unique=True)][:k]
            tail = self.order[-len(excluded) - 1:]
            last = tail[~np.isin(tail, excluded, assume_unique=True)]
            tops.add(top, len(top) and self.counts[top[0]] == self.counts[last[-1]])
        return tops
