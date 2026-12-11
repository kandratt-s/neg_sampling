"""Ранжирование по графу соседей товаров."""

from dataclasses import dataclass, field
from typing import ClassVar, Self

import numpy as np
from scipy.sparse import csr_matrix

from pipeline.ranking import RankedBatch, row_items, unseen_prefix
from pipeline.tools.artifacts import _Progress
from pipeline.tools.model_inputs import Fold

from .base import ModelInterface


@dataclass(eq=False)
class ItemKNN(ModelInterface):
    """Ранжирование по графу косинусных соседей товаров."""

    NAME = "item_knn"

    neighbors: int = 20
    num_threads: int = 4
    graph: csr_matrix = field(init=False, repr=False)
    TUNING: ClassVar = ({"neighbors": 10}, {"neighbors": 40})

    @staticmethod
    def prepare(fold: Fold):
        return fold.matrix(transpose=True)

    def fit(self, item_users: csr_matrix, report: _Progress | None = None) -> Self:
        """Построить граф косинусных соседей без петель."""
        from implicit.nearest_neighbours import ItemItemRecommender, normalize

        report = report or _Progress("Item-KNN")
        items = item_users.shape[0]
        neighbors = self.neighbors
        if item_users.nnz:
            model = ItemItemRecommender(K=min(neighbors + 1, items), num_threads=self.num_threads)
            report("нормализация матрицы для Item-KNN")
            weighted = normalize(item_users).T.tocsr()
            del item_users
            report(f"поиск соседей Item-KNN — {items:,} товаров")
            model.fit(weighted, show_progress=report.enabled)
            del weighted
            report("сборка графа соседей")
            similarity = model.similarity
            similarity.setdiag(0)
            similarity.eliminate_zeros()
            # При ничьей библиотека может не включить сам товар в K+1.
            for row in np.flatnonzero(np.diff(similarity.indptr) > neighbors):
                start, end = similarity.indptr[row:row + 2]
                indices, scores = similarity.indices[start:end], similarity.data[start:end]
                scores[np.lexsort((-indices, scores))[0]] = 0
            similarity.eliminate_zeros()
        else:
            similarity = csr_matrix((items, items), dtype=np.float64)
        self.graph = similarity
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
        for row in range(scores.shape[0]):
            start, end = scores.indptr[row:row + 2]
            items, values = scores.indices[start:end], scores.data[start:end]
            excluded = row_items(seen, row)
            eligible = ~np.isin(items, excluded, assume_unique=True)
            items, values = items[eligible], values[eligible]
            top = items[np.lexsort((items, -values))[:k]]
            if len(top) < k:
                fallback = unseen_prefix(self.graph.shape[1], np.union1d(excluded, top), k - len(top))
                top = np.concatenate((top, fallback))
            tied = not len(items) or (len(items) == self.graph.shape[1] - len(excluded)
                                      and np.all(values == values[0]))
            tops.add(top, tied)
        return tops
