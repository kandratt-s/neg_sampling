"""Метрики ранжирования по пользователям и группам."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

from pipeline.ranking import Ranker, RankingData, rank_users
from pipeline.tools.progress import Progress


METRIC_NAMES = ("Recall", "NDCG", "Coverage")


@dataclass(frozen=True)
class Scores:
    ks: Sequence[int]
    recall: np.ndarray
    ndcg: np.ndarray
    top: np.ndarray
    index_only: np.ndarray
    catalog_size: int

    def columns(self) -> dict[str, np.ndarray]:
        return {f"{name}@{k}": values[:, i]
                for name, values in (("Recall", self.recall), ("NDCG", self.ndcg))
                for i, k in enumerate(self.ks)}

    def summary(self, mask: np.ndarray) -> dict:
        count = int(mask.sum())
        metrics = {name: float(values[mask].mean()) if count else None for name, values in self.columns().items()}
        hits = {}
        # Последняя ячейка принимает −1 из неполных топов и не входит в покрытие.
        covered = np.zeros(self.catalog_size + 1, dtype=bool)
        start = 0
        for i, k in sorted(enumerate(self.ks), key=lambda pair: pair[1]):
            covered[self.top[mask, start:k]] = True
            start = k
            distinct = np.count_nonzero(covered[:-1])
            coverage = distinct / self.catalog_size if self.catalog_size else 0.0
            metrics[f"Coverage@{k}"] = coverage if count else None
            hits[str(k)] = int(np.count_nonzero(self.recall[mask, i]))
        return {"users": count, "users_with_hit": hits, "metrics": metrics,
                "index_only_share": float(self.index_only[mask].mean()) if count else None}

    def groups(self, warm: np.ndarray, targets: np.ndarray) -> dict:
        eligible = targets > 0
        masks = {
            "all": np.ones(len(warm), dtype=bool),
            "warm": warm, "cold": ~warm,
            "eligible": eligible,
            "warm_eligible": warm & eligible, "cold_eligible": ~warm & eligible,
            "no_target": ~eligible,
        }
        return {name: self.summary(mask) for name, mask in masks.items()}

    def users(self, ids: pl.Series, warm: np.ndarray, targets: np.ndarray) -> pl.DataFrame:
        if self.top.shape[1]:
            top = pl.Series("top", self.top).arr.to_list()
            top = top.list.eval(pl.element().filter(pl.element() >= 0))
        else:
            top = pl.Series("top", [[] for _ in warm], dtype=pl.List(pl.Int32))
        return pl.DataFrame({"user_id": ids, "warm": warm, "targets": targets,
                             "index_only": self.index_only, **self.columns(), "top": top})


def user_metrics(top: np.ndarray, relevant: csr_matrix, ks: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Посчитать Recall и NDCG для всех K за один проход по выдачам."""
    n, width = top.shape
    cutoffs = np.minimum(ks, width)
    discounts = 1.0 / np.log2(np.arange(width) + 2)
    ideal_dcg = np.concatenate(([0.0], np.cumsum(discounts)))
    recall = np.zeros((n, len(ks)))
    ndcg = np.zeros_like(recall)
    targets = np.diff(relevant.indptr)
    active = np.flatnonzero(targets)
    # Не разворачиваем разреженную матрицу целей в пользователей × каталог.
    batch = max(1, 1_000_000 // max(1, width))
    for start in range(0, len(active), batch):
        rows = active[start:start + batch]
        items = top[rows]
        matches = relevant[np.repeat(rows, width), items.ravel()]
        hits = np.asarray(matches).reshape(items.shape) > 0
        hits[items < 0] = False  # −1 заполняет недостающие позиции.
        counts = targets[rows, None]
        recall[rows] = hits.cumsum(axis=1)[:, cutoffs - 1] / counts
        dcg = (hits * discounts).cumsum(axis=1)[:, cutoffs - 1]
        ndcg[rows] = dcg / ideal_dcg[np.minimum(cutoffs, counts)]
    return recall, ndcg


def ranking_metrics(
    rank: Ranker, data: RankingData, ks: Sequence[int], *, report: Progress, dense: bool = False,
    workers: int | None = None,
) -> Scores:
    top, index_only = rank_users(rank, data, max(ks), report, dense=dense, workers=workers)
    with report.step(f"Расчёт Recall и NDCG · {len(data.users):,} пользователей"):
        recall, ndcg = user_metrics(top, data.relevant, ks)
    return Scores(ks, recall, ndcg, top, index_only, data.shape[1])
