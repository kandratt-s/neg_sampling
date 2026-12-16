"""Ранжирование по всему каталогу с исключением истории пользователя."""

import os
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import batched
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from pipeline.tools.progress import Progress


ItemIndices = NDArray[np.integer[Any]]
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


def row_items(matrix: csr_matrix, row: int) -> ItemIndices:
    start, end = matrix.indptr[row:row + 2]
    return matrix.indices[start:end]


def unseen_prefix(size: int, excluded: ItemIndices, k: int) -> ItemIndices:
    """Вернуть первые k индексов каталога вне отсортированного множества excluded."""
    positions = np.arange(min(k, size - len(excluded)))
    return positions + np.searchsorted(excluded - np.arange(len(excluded)), positions, side="right")


def unseen_mask(items: ItemIndices, seen: ItemIndices) -> np.ndarray:
    """Проверить кандидатов по отсортированной строке истории CSR."""
    if not len(seen):
        return np.ones(len(items), dtype=bool)
    if len(seen) == 1:
        return items != seen[0]
    positions = np.searchsorted(seen, items)
    return items != seen.take(positions, mode="clip")


def dense_top(scores: np.ndarray, seen: ItemIndices, k: int) -> ItemIndices:
    """Найти точный топ-K, разрешая ничьи по возрастанию индекса товара."""
    if not np.isfinite(scores).all():
        raise ValueError("Модель вернула NaN или бесконечные оценки")
    k = min(k, len(scores) - len(seen))
    if k == 0:
        return np.empty(0, dtype=np.intp)
    scores[seen] = -np.inf
    # K-й максимум блоков — нижняя граница K-й оценки по всему каталогу.
    # Сохраняем все равные границе элементы, в том числе из последнего неполного блока.
    block_size = 512
    n_blocks = len(scores) // block_size
    if n_blocks >= max(16, 2 * k):
        blocks = scores[:n_blocks * block_size].reshape(n_blocks, block_size)
        maxima = blocks.max(axis=1)
        cutoff = np.partition(maxima, -k)[-k]
        candidates = np.flatnonzero(scores >= cutoff)
        return candidates[_top_indices(scores[candidates], k)]
    return _top_indices(scores, k)


def _top_indices(scores: np.ndarray, k: int) -> ItemIndices:
    boundary = np.partition(scores, -k)[-k]
    better = np.flatnonzero(scores > boundary)
    ties = np.flatnonzero(scores == boundary)[:k - len(better)]
    top = np.concatenate((better, ties))
    return top[np.lexsort((top, -scores[top]))]


def ranking_options(ks: Iterable[int]) -> list[int]:
    """Проверить и отсортировать уникальные значения K."""
    ks = tuple(ks)
    if not ks or any(type(k) is not int or not 1 <= k <= np.iinfo(np.int64).max for k in ks):
        raise ValueError("Укажите положительные целые K")
    return sorted(set(ks))


def rank_users(
    rank: Ranker, data: RankingData, k: int, report: Progress, *, dense: bool = False,
    workers: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Ранжировать батчами в порядке строк. Индекс −1 заполняет неполные топы."""
    n = len(data.users)
    catalog = data.shape[1]
    k = min(k, catalog)
    items = np.full((n, k), -1, dtype=np.int32)
    index_only = np.zeros(n, dtype=bool)
    if not n:
        report("ранжирование — 0/0 пользователей")
        return items, index_only

    batch, workers = _batch_plan(n, catalog, dense, workers)
    report(f"Ранжирование · пользователей {n:,} · товаров {catalog:,} · потоков {workers} · батч {batch}")
    starts = range(0, n, batch)

    def recommend(start: int):
        part = slice(start, start + batch)
        return rank(data.users[part], data.seen[part], data.positive[part], k)

    with tqdm(total=n, desc=f"{report.label}: ранжирование", unit="польз.", disable=not report.enabled) as bar:
        for start, tops in _rank_batches(recommend, starts, workers, dense):
            if isinstance(tops, RankedBatch):
                index_only[start:start + len(tops)] = tops.index_only
            for row, top in enumerate(tops, start):
                items[row, :len(top)] = top
            bar.update(len(tops))
    return items, index_only


def _batch_plan(users: int, catalog: int, dense: bool, workers: int | None = None) -> tuple[int, int]:
    if workers is None:
        workers = 8 if dense else 1
    if type(workers) is not int or workers < 1:
        raise ValueError("Число потоков ранжирования должно быть положительным целым")
    batch = 1024
    if dense:
        # На Books 32 строки float32 занимают до 57 МиБ. Для более крупных каталогов уменьшаем батч.
        batch = max(1, min(32, (64 << 20) // (4 * max(1, catalog))))
        if catalog < 25_000:
            workers = 1
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return batch, min(workers, cpus, (users + batch - 1) // batch)


def _rank_batches(recommend, starts: range, workers: int, dense: bool):
    with threadpool_limits(limits=1, user_api="blas") if dense else nullcontext():
        if workers == 1:
            for start in starts:
                yield start, recommend(start)
            return
        with ThreadPoolExecutor(workers) as pool:
            # Ограничиваем очередь задач при большом числе маленьких батчей ALS.
            for block in batched(starts, workers * 8):
                yield from zip(block, pool.map(recommend, block))
