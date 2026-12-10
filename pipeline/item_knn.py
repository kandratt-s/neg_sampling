"""Собрать бинарную CSR-матрицу товары × пользователи для Item-KNN."""

import sys
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any

if not __package__:  # python pipeline/item_knn.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from numpy.typing import NDArray

from pipeline.tools.artifacts import _Progress
from pipeline.tools.cli import run_cli
from pipeline.tools.model_inputs import ItemIndices, Scorer, build_model, write_csr


DEFAULTS = {"neighbors": 20, "num_threads": 4}
OUTPUT = "item_users.npz"
# Общая подготовка сохраняет бинарную CSR с товарами по строкам.
prepare = partial(build_model, model="item_knn", output=OUTPUT,
                  writer=partial(write_csr, row="item", col="user", dtype="bool"))


def fit(path: Path, params: Mapping[str, Any], report: _Progress) -> dict[str, NDArray[Any]]:
    """Построить граф косинусных соседей из CSR товаров и пользователей.

    Вернуть массивы CSR для записи в NPZ. На каждом товаре оставить до neighbors соседей,
    исключив ребро товара к самому себе.
    """
    from implicit.nearest_neighbours import ItemItemRecommender, normalize
    from scipy.sparse import csr_matrix, load_npz

    report("чтение матрицы взаимодействий")
    item_users = load_npz(path)
    items = item_users.shape[0]
    neighbors = params["neighbors"]
    if item_users.nnz:
        model = ItemItemRecommender(K=min(neighbors + 1, items), num_threads=params["num_threads"])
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
        # При равенстве косинусов библиотека может не включить сам товар в K+1.
        for row in np.flatnonzero(np.diff(similarity.indptr) > neighbors):
            start, end = similarity.indptr[row:row + 2]
            indices, scores = similarity.indices[start:end], similarity.data[start:end]
            scores[np.lexsort((-indices, scores))[0]] = 0
        similarity.eliminate_zeros()
    else:
        similarity = csr_matrix((items, items), dtype=np.float64)
    return {"data": similarity.data, "indices": similarity.indices, "indptr": similarity.indptr,
            "shape": np.array(similarity.shape)}


def scorer(arrays: Mapping[str, NDArray[Any]], shape: tuple[int, int]) -> Scorer:
    """Оценивать кандидатов суммой близостей к товарам из положительной истории пользователя."""
    from scipy.sparse import csr_matrix

    items = shape[1]
    if tuple(arrays["shape"]) != (items, items):
        raise ValueError("Размер сохранённой матрицы Item-KNN не совпадает с каталогом")
    graph = csr_matrix((arrays["data"], arrays["indices"], arrays["indptr"]), shape=(items, items))
    graph.check_format(full_check=True)

    def score(
        user: int | np.integer[Any], history: ItemIndices, candidates: ItemIndices,
    ) -> NDArray[np.float64]:
        """Сложить косинусные близости из положительной истории для отсортированных кандидатов."""
        scores = np.zeros(candidates.size)
        for item in history:
            start, end = graph.indptr[item:item + 2]
            indices = graph.indices[start:end]
            positions = np.searchsorted(candidates, indices)
            matched = candidates[np.minimum(positions, candidates.size - 1)] == indices
            scores[positions[matched]] += graph.data[start:end][matched]
        return scores

    return score


if __name__ == "__main__":
    raise SystemExit(run_cli(__doc__, prepare, min_rating=True, input_arg="train", partition=True))
