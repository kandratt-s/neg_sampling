"""Подготовить данные фолда и посчитать метрики по всему обучающему каталогу."""

import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from pipeline.tools.artifacts import _Progress


ItemIndices = NDArray[np.integer[Any]]
METRIC_NAMES = ("Recall", "NDCG", "Coverage")
Ranker = Callable[[ItemIndices, csr_matrix, csr_matrix, int], list[ItemIndices]]


@dataclass(frozen=True)
class RankingData:
    shape: tuple[int, int]
    users: ItemIndices
    seen: csr_matrix
    positive: csr_matrix
    relevant: csr_matrix
    positive_pairs: int
    user_ids: pl.Series | None = None


class RankedBatch(list):
    """Топы и признак равенства всех доступных оценок до выбора по индексу."""

    def __init__(self):
        super().__init__()
        self.index_only = []

    def add(self, top, tied):
        self.append(top)
        self.index_only.append(bool(len(top) and tied))


def evaluation_data(
    train: pl.LazyFrame, holdout: pl.DataFrame, threshold: int | float, axes: Mapping[str, pl.DataFrame],
) -> RankingData:
    """Привязать всех пользователей фолда к словарям обучающего корпуса."""
    fold = holdout.select("user_id", "item_id", "rating")
    items, users = axes["item"], axes["user"]
    cohort = (fold.select("user_id").unique().sort("user_id").with_row_index("row")
              .join(users, on="user_id", how="left", maintain_order="left"))
    history = (
        train.join(cohort.lazy().select("user_id", "row"), on="user_id")
        .join(items.lazy(), on="item_id").group_by("row", "item_idx")
        .agg(pl.col("rating").max())
        .collect(engine="streaming")
    )
    positives = fold.filter(pl.col("rating") >= threshold).select("user_id", "item_id").unique()
    relevant = (positives.join(cohort.select("user_id", "row"), on="user_id").join(items, on="item_id")
                .join(history.select("row", "item_idx"), on=("row", "item_idx"), how="anti"))

    def matrix(pairs: pl.DataFrame) -> csr_matrix:
        return csr_matrix((np.ones(pairs.height, dtype=np.float32), (pairs["row"], pairs["item_idx"])),
                          shape=(cohort.height, items.height))

    return RankingData((users.height, items.height), cohort["user_idx"].cast(pl.Int64).fill_null(-1).to_numpy(),
                       matrix(history), matrix(history.filter(pl.col("rating") >= threshold)), matrix(relevant),
                       positives.height, cohort["user_id"].cast(pl.String))


def row_items(matrix: csr_matrix, row: int) -> ItemIndices:
    start, end = matrix.indptr[row:row + 2]
    return matrix.indices[start:end]


def unseen_prefix(size: int, excluded: ItemIndices, k: int) -> ItemIndices:
    """Вернуть первые k индексов каталога вне отсортированного множества excluded."""
    positions = np.arange(min(k, size - len(excluded)))
    return positions + np.searchsorted(excluded - np.arange(len(excluded)), positions, side="right")


def dense_top(scores: np.ndarray, seen: ItemIndices, k: int) -> ItemIndices:
    """Найти точный топ-K, разрешая ничьи по возрастанию индекса товара."""
    if not np.isfinite(scores).all():
        raise ValueError("Модель вернула NaN или бесконечные оценки")
    k = min(k, len(scores) - len(seen))
    if k == 0:
        return np.empty(0, dtype=np.intp)
    scores[seen] = -np.inf
    boundary = np.partition(scores, len(scores) - k)[-k]
    better = np.flatnonzero(scores > boundary)
    ties = np.flatnonzero(scores == boundary)[:k - len(better)]
    top = np.concatenate((better, ties))
    return top[np.lexsort((top, -scores[top]))]


def ranking_metrics(
    rank: Ranker, data: RankingData, ks: Sequence[int], *, report: _Progress, details: dict | None = None,
) -> tuple[int, dict[str, float | None]]:
    """Усреднить Recall и NDCG по всем пользователям фолда и посчитать покрытие каталога."""
    user_count = len(data.users)
    if not user_count:
        report("ранжирование — 0/0 пользователей")

    catalog_size = data.shape[1]
    max_rank = min(max(ks), catalog_size)
    cutoffs = np.minimum(ks, max_rank)
    ranks = np.arange(1, max_rank + 1)
    discounts = 1.0 / np.log2(ranks + 1)
    ideal_dcg = np.concatenate(([0.0], np.cumsum(discounts)))
    recall = np.zeros((user_count, len(ks)))
    ndcg = np.zeros_like(recall)
    index_only = np.zeros(user_count, dtype=bool)
    top_items = np.full((user_count, max_rank), -1, dtype=np.int32)

    # Ограничить размер плотной матрицы скоринга ALS на поток примерно 16 МиБ.
    batch = max(1, min(256, (16 << 20) // (4 * max(1, catalog_size))))
    workers = max(1, min(8, len(os.sched_getaffinity(0)), (user_count + batch - 1) // batch))

    def recommend(start: int) -> list[ItemIndices]:
        part = slice(start, start + batch)
        return rank(data.users[part], data.seen[part], data.positive[part], max_rank)

    with (threadpool_limits(limits=1, user_api="blas"), ThreadPoolExecutor(workers) as pool,
          tqdm(total=user_count, desc=f"{report.label}: ранжирование", unit="польз.",
               disable=not report.enabled) as progress):
        for start, tops in zip(range(0, user_count, batch), pool.map(recommend, range(0, user_count, batch))):
            if isinstance(tops, RankedBatch):
                index_only[start:start + len(tops)] = tops.index_only
            for row, top in enumerate(tops, start):
                top_items[row, :len(top)] = top
                truth = row_items(data.relevant, row)
                if len(top) and len(truth):
                    hits = np.isin(top, truth, assume_unique=True)
                    last = np.minimum(cutoffs, len(top)) - 1
                    recall[row] = hits.cumsum()[last] / len(truth)
                    ndcg[row] = (hits * discounts[:len(top)]).cumsum()[last] / ideal_dcg[np.minimum(cutoffs, len(truth))]
            progress.update(len(tops))

    warm = np.diff(data.positive.indptr) > 0
    targets = np.diff(data.relevant.indptr)
    eligible = targets > 0
    columns = {f"{name}@{k}": values[:, i] for name, values in (("Recall", recall), ("NDCG", ndcg))
               for i, k in enumerate(ks)}

    def summary(mask):
        count = int(mask.sum())
        metrics = {key: float(values[mask].mean()) if count else None for key, values in columns.items()}
        hits = {}
        for i, k in enumerate(ks):
            items = top_items[mask, :cutoffs[i]]
            coverage = len(np.unique(items[items >= 0])) / catalog_size if catalog_size else 0.0
            metrics[f"Coverage@{k}"] = coverage if count else None
            hits[str(k)] = int(np.count_nonzero(recall[mask, i]))
        return {"users": count, "users_with_hit": hits, "metrics": metrics,
                "index_only_share": float(index_only[mask].mean()) if count else None}

    overall = summary(np.ones(user_count, dtype=bool))
    if details is not None:
        groups = {"all": overall, "warm": summary(warm), "cold": summary(~warm),
                  "eligible": summary(eligible), "warm_eligible": summary(warm & eligible),
                  "cold_eligible": summary(~warm & eligible), "no_target": summary(~eligible)}
        table = pl.DataFrame({"user_id": data.user_ids, "warm": warm, "targets": targets,
                              "index_only": index_only, **columns})
        tops = pl.Series("top", top_items, dtype=pl.Array(pl.Int32, max_rank)).arr.to_list() if max_rank else (
            pl.Series("top", [[] for _ in range(user_count)], dtype=pl.List(pl.Int32)))
        details.update(groups=groups, table=table.with_columns(tops).with_columns(
            pl.col("top").list.eval(pl.element().filter(pl.element() >= 0))))
    return user_count, overall["metrics"]


def ranking_options(ks: Iterable[int]) -> list[int]:
    """Проверить и отсортировать уникальные значения K."""
    ks = tuple(ks)
    if not ks or any(type(k) is not int or not 1 <= k <= np.iinfo(np.int64).max for k in ks):
        raise ValueError("Укажите положительные целые K")
    return sorted(set(ks))
