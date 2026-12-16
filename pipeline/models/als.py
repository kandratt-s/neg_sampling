"""Ранжирование по факторам implicit ALS."""

from dataclasses import dataclass, field, fields
from typing import Self

import numpy as np
from scipy.sparse import csr_matrix

from pipeline.ranking import RankedBatch, dense_top, row_items, unseen_prefix
from pipeline.tools.model_inputs import Fold
from pipeline.tools.progress import Progress

from .base import ModelInterface


@dataclass(eq=False)
class ALS(ModelInterface):
    """Ранжирование по факторам implicit ALS."""

    NAME = "als"
    RANKING_THREADS = 8
    DENSE_SCORES = True

    factors: int = 64
    regularization: float = 0.01
    alpha: float = 1.0
    iterations: int = 10
    random_state: int = 42
    num_threads: int = 4
    use_native: bool = True
    use_cg: bool = True
    calculate_training_loss: bool = False

    user_factors: np.ndarray = field(init=False, repr=False)
    item_factors: np.ndarray = field(init=False, repr=False)

    @staticmethod
    def prepare(fold: Fold):
        return fold.matrix()

    def fit(self, interactions: csr_matrix, report: Progress | None = None) -> Self:
        """Обучить активную подматрицу и вернуть факторы к исходной нумерации."""
        n_users, n_items = interactions.shape
        if not interactions.nnz:
            self.user_factors = np.zeros((n_users, self.factors), dtype=np.float32)
            self.item_factors = np.zeros((n_items, self.factors), dtype=np.float32, order="F")
            return self

        active_users = np.diff(interactions.indptr) > 0
        active_items = np.zeros(n_items, dtype=bool)
        active_items[interactions.indices] = True
        if not active_users.all():
            interactions = interactions[active_users]
        if not active_items.all():
            interactions = interactions[:, active_items]

        model = self._fit_active(interactions, report or Progress("ALS"))
        self.user_factors = _restore_rows(model.user_factors, active_users)
        # Столбцы храним подряд, чтобы item_factors.T был непрерывным без копии в каждом батче.
        self.item_factors = _restore_rows(model.item_factors, active_items, order="F")
        return self

    def _fit_active(self, interactions: csr_matrix, report: Progress):
        from implicit.cpu.als import AlternatingLeastSquares
        from threadpoolctl import threadpool_limits

        def completed(iteration, elapsed, _loss):
            report(f"ALS — итерация {iteration + 1}/{self.iterations} ({elapsed:.1f} с)")

        report(f"обучение ALS — {self.iterations} итераций, {interactions.nnz:,} положительных пар")
        with threadpool_limits(limits=1, user_api="blas"):
            params = {param.name: getattr(self, param.name) for param in fields(self) if param.init}
            model = AlternatingLeastSquares(**params)
            model.fit(interactions, show_progress=False, callback=completed if report.enabled else None)
        return model

    def matches_shape(self, users: int, items: int) -> bool:
        return self.user_factors.shape == (users, self.factors) and self.item_factors.shape == (items, self.factors)

    def state_dict(self) -> dict[str, np.ndarray]:
        return {"user_factors": self.user_factors, "item_factors": self.item_factors}

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        self.user_factors = state["user_factors"]
        self.item_factors = np.asfortranarray(state["item_factors"])

    def rank(self, users, seen, positive, k):
        warm = (users >= 0) & (np.diff(positive.indptr) > 0)
        scores = iter(self.user_factors[users[warm]] @ self.item_factors.T)
        tops = RankedBatch()
        default = np.arange(min(k, len(self.item_factors)))
        for row, active in enumerate(warm):
            excluded = row_items(seen, row)
            if active:
                values = next(scores)
                top = dense_top(values, excluded, k)
                # dense_top уже заменил просмотренные оценки на -inf.
                tied = (len(top) and values[top[0]] == values[top[-1]]
                        and np.count_nonzero(values == values[top[0]]) == len(values) - len(excluded))
                tops.add(top, tied)
            else:
                top = unseen_prefix(len(self.item_factors), excluded, k) if len(excluded) else default
                tops.add(top, True)
        return tops


def _restore_rows(factors: np.ndarray, active: np.ndarray, *, order: str = "C") -> np.ndarray:
    """У пользователей и товаров без положительной истории факторы нулевые."""
    if active.all():
        return np.asarray(factors, order=order)
    restored = np.zeros((len(active), factors.shape[1]), dtype=factors.dtype, order=order)
    restored[active] = factors
    return restored
