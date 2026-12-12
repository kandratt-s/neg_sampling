"""Ранжирование по графу соседей товаров."""

from dataclasses import dataclass, field
from typing import Self

import numpy as np
from scipy.sparse import csr_matrix

from pipeline.ranking import RankedBatch, row_items, unseen_mask, unseen_prefix
from pipeline.tools.model_inputs import Fold
from pipeline.tools.progress import Progress

from .base import ModelInterface


@dataclass(eq=False)
class ItemKNN(ModelInterface):
    """Ранжирование по графу косинусных соседей товаров."""

    NAME = "item_knn"

    neighbors: int = 20
    num_threads: int = 4
    graph: csr_matrix = field(init=False, repr=False)

    @staticmethod
    def prepare(fold: Fold):
        return fold.matrix(transpose=True)

    def fit(self, item_users: csr_matrix, report: Progress | None = None) -> Self:
        """Построить граф косинусных соседей без петель."""
        from implicit.nearest_neighbours import all_pairs_knn, normalize

        report = report or Progress("Item-KNN")
        items = item_users.shape[0]
        if not item_users.nnz:
            self.graph = csr_matrix((items, items), dtype=np.float64)
            return self

        report("нормализация матрицы для Item-KNN")
        weighted = normalize(item_users).T.tocsr()
        report(f"поиск соседей Item-KNN — {items:,} товаров")
        neighbors = min(self.neighbors + 1, items)
        graph = all_pairs_knn(weighted, neighbors, num_threads=self.num_threads, show_progress=report.enabled)
        del weighted
        self.graph = _remove_self_neighbors(graph.tocsr(), self.neighbors)
        return self

    def matches_shape(self, users: int, items: int) -> bool:
        return self.graph.shape == (items, items)

    def state_dict(self) -> dict[str, np.ndarray]:
        return {"data": self.graph.data, "indices": self.graph.indices, "indptr": self.graph.indptr,
                "shape": np.array(self.graph.shape)}

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        self.graph = csr_matrix((state["data"], state["indices"], state["indptr"]), shape=tuple(state["shape"]))

    def rank(self, users, seen, positive, k):
        scores = positive @ self.graph
        tops = RankedBatch()
        default = np.arange(min(k, self.graph.shape[1]))
        for row in range(scores.shape[0]):
            start, end = scores.indptr[row:row + 2]
            items, values = scores.indices[start:end], scores.data[start:end]
            excluded = row_items(seen, row)
            if not len(items):
                top = unseen_prefix(self.graph.shape[1], excluded, k) if len(excluded) else default
                tops.add(top, True)
                continue
            eligible = unseen_mask(items, excluded)
            items, values = items[eligible], values[eligible]
            top = items[np.lexsort((items, -values))[:k]]
            if len(top) < k:
                fallback = unseen_prefix(self.graph.shape[1], np.union1d(excluded, top), k - len(top))
                top = np.concatenate((top, fallback))
            tied = not len(items) or (len(items) == self.graph.shape[1] - len(excluded)
                                      and np.all(values == values[0]))
            tops.add(top, tied)
        return tops


def _remove_self_neighbors(graph: csr_matrix, limit: int) -> csr_matrix:
    graph.setdiag(0)
    graph.eliminate_zeros()
    # При ничьей среди K+1 соседей может не оказаться самого товара.
    for row in np.flatnonzero(np.diff(graph.indptr) > limit):
        start, end = graph.indptr[row:row + 2]
        indices, scores = graph.indices[start:end], graph.data[start:end]
        weakest = np.lexsort((-indices, scores))[0]
        scores[weakest] = 0
    graph.eliminate_zeros()
    return graph
