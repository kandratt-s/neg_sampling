"""Ранжирование по факторам implicit ALS."""

from dataclasses import dataclass, field, fields
from typing import ClassVar, Self

import numpy as np
from scipy.sparse import csr_matrix

from pipeline.ranking import RankedBatch, dense_top, row_items, unseen_prefix
from pipeline.tools.artifacts import _Progress
from pipeline.tools.model_inputs import Fold

from .base import ModelInterface


@dataclass(eq=False)
class ALS(ModelInterface):
    """Ранжирование по факторам implicit ALS."""

    NAME = "als"

    factors: int = 64
    regularization: float = 0.01
    alpha: float = 1.0
    iterations: int = 10
    random_state: int = 42
    num_threads: int = 8
    use_native: bool = True
    use_cg: bool = True
    calculate_training_loss: bool = False

    user_factors: np.ndarray = field(init=False, repr=False)
    item_factors: np.ndarray = field(init=False, repr=False)
    TUNING: ClassVar = ({"factors": 32}, {"regularization": 0.1})

    @staticmethod
    def prepare(fold: Fold):
        return fold.matrix()

    def fit(self, interactions: csr_matrix, report: _Progress | None = None) -> Self:
        """Обучить факторы только для строк и столбцов с положительным сигналом."""
        from implicit.cpu.als import AlternatingLeastSquares
        from threadpoolctl import threadpool_limits

        report = report or _Progress("ALS")
        n_users, n_items = interactions.shape
        active_users = np.diff(interactions.indptr) > 0
        active_items = np.zeros(n_items, dtype=bool)
        active_items[interactions.indices] = True
        if not interactions.nnz:
            self.user_factors = np.zeros((n_users, self.factors), dtype=np.float32)
            self.item_factors = np.zeros((n_items, self.factors), dtype=np.float32)
            return self
        if not active_users.all():
            interactions = interactions[active_users]
        if not active_items.all():
            interactions = interactions[:, active_items]

        def completed(iteration, elapsed, _loss):
            report(f"ALS — итерация {iteration + 1}/{self.iterations} ({elapsed:.1f} с)")

        report(f"обучение ALS — {self.iterations} итераций, {interactions.nnz:,} положительных пар")
        with threadpool_limits(limits=1, user_api="blas"):
            params = {param.name: getattr(self, param.name) for param in fields(self) if param.init}
            model = AlternatingLeastSquares(**params)
            model.fit(interactions, show_progress=False, callback=completed if report.enabled else None)

        for kind, active in (("user", active_users), ("item", active_items)):
            name = f"{kind}_factors"
            factors = getattr(model, name)
            if not active.all():
                expanded = np.zeros((len(active), factors.shape[1]), dtype=factors.dtype)
                expanded[active] = factors
                factors = expanded
            setattr(self, name, factors)
        return self

    def matches_shape(self, users: int, items: int) -> bool:
        return self.user_factors.shape == (users, self.factors) and self.item_factors.shape == (items, self.factors)

    def state_dict(self) -> dict[str, np.ndarray]:
        return {"user_factors": self.user_factors, "item_factors": self.item_factors}

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        self.user_factors = state["user_factors"]
        self.item_factors = state["item_factors"]

    def rank(self, users, seen, positive, k):
        warm = (users >= 0) & (np.diff(positive.indptr) > 0)
        scores = iter(self.user_factors[users[warm]] @ self.item_factors.T)
        tops = RankedBatch()
        for row, active in enumerate(warm):
            excluded = row_items(seen, row)
            if active:
                values = next(scores)
                top = dense_top(values, excluded, k)
                # dense_top уже заменил просмотренные оценки на -inf.
                tied = len(top) and np.count_nonzero(values == values[top[0]]) == len(values) - len(excluded)
                tops.add(top, tied)
            else:
                tops.add(unseen_prefix(len(self.item_factors), excluded, k), True)
        return tops
