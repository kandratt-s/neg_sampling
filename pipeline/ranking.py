"""Подготовить кандидатов и посчитать метрики ранжирования."""

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import polars as pl
from tqdm import tqdm

from pipeline.tools.artifacts import _Progress
from pipeline.tools.model_inputs import ItemIndices, Scorer, axis


METRIC_NAMES = ("Recall", "NDCG", "Coverage")


def evaluation_data(
    train_paths: list[Path], holdout_path: Path, threshold: int | float,
) -> tuple[tuple[int, int], pl.DataFrame, pl.DataFrame, int]:
    """Подготовить историю и релевантные пары с индексами обучающего каталога.

    Релевантны товары из отложенной части с оценкой от threshold, которых ещё нет в истории
    пользователя. У пользователя должна быть положительная обучающая история.
    Вернуть размеры (число пользователей, число товаров), историю, релевантные пары
    и число уникальных положительных пар в отложенной части до этих фильтров.
    """
    train = pl.scan_parquet(train_paths)
    users = axis(train, "user").collect(engine="streaming")
    items = axis(train, "item").collect(engine="streaming")
    positives = (
        pl.scan_parquet(holdout_path)
        .filter(pl.col("rating") >= threshold)
        .select("user_id", "item_id")
        .unique()
        .collect(engine="streaming")
    )
    known_pairs = (positives.join(users, on="user_id").join(items, on="item_id")
                   .select("user_id", "user_idx", "item_idx"))
    known_users = known_pairs.select("user_id", "user_idx").unique()
    history = (
        train.join(known_users.lazy(), on="user_id")
        .join(items.lazy(), on="item_id")
        .group_by("user_idx", "item_idx")
        .agg((pl.col("rating").max() >= threshold).alias("positive"))
        .sort("user_idx", "item_idx")
        .collect(engine="streaming")
    )
    warm_users = history.filter("positive").select("user_idx").unique()
    relevant = (
        known_pairs.select("user_idx", "item_idx")
        .join(warm_users, on="user_idx", how="semi")
        .join(history.select("user_idx", "item_idx"), on=("user_idx", "item_idx"), how="anti")
        .sort("user_idx", "item_idx")
    )
    return (users.height, items.height), history, relevant, positives.height


def sample_candidates(
    rng: np.random.Generator, n_items: int, seen: ItemIndices, relevant: ItemIndices, size: int,
) -> ItemIndices:
    """Собрать отсортированный список кандидатов одного пользователя.

    Добавить к релевантным товарам до size фоновых товаров, выбранных равномерно без повторов.
    Фоновые товары выбираются вне истории и релевантных пар.
    """
    excluded = np.union1d(seen, relevant)
    available = n_items - excluded.size
    positions = rng.choice(available, size=min(size, available), replace=False)
    # Вернуть пропущенные индексы, чтобы позиции выборки стали индексами каталога.
    excluded_positions = excluded - np.arange(excluded.size)
    background = positions + np.searchsorted(excluded_positions, positions, side="right")
    return np.sort(np.concatenate((relevant, background)))


def ranking_metrics(
    score: Scorer, shape: tuple[int, int], history: pl.DataFrame, relevant: pl.DataFrame,
    ks: Sequence[int], negative_samples: int, seed: int, *, report: _Progress,
) -> tuple[int, dict[str, float | None]]:
    """Ранжировать кандидатов и вернуть число пользователей и метрики при каждом K.

    history и relevant должны быть отсортированы по user_idx. negative_samples задаёт
    максимум фоновых товаров на пользователя, seed фиксирует выборку.
    Coverage@K делится на размер обучающего каталога. При пустой выборке метрики равны None.
    """
    rng = np.random.default_rng(seed)
    users, starts = np.unique(relevant["user_idx"].to_numpy(), return_index=True)
    user_count = int(users.size)
    if not user_count:
        report("ранжирование — 0/0 пользователей")
        return 0, {f"{name}@{k}": None for name in METRIC_NAMES for k in ks}

    relevant_offsets = np.append(starts, relevant.height)
    history_users = history["user_idx"].to_numpy()
    left = np.searchsorted(history_users, users, side="left")
    right = np.searchsorted(history_users, users, side="right")
    seen_items = history["item_idx"].to_numpy()
    positive_history = history["positive"].to_numpy()
    relevant_items = relevant["item_idx"].to_numpy()

    cutoffs = np.asarray(ks, dtype=np.int64)
    catalog_size = shape[1]
    max_rank = min(max(ks), catalog_size)
    ranks = np.arange(1, max_rank + 1)
    discounts = 1.0 / np.log2(ranks + 1)
    best_rank_by_item = np.full(catalog_size, max_rank + 1)
    ideal_dcg = np.concatenate(([0.0], np.cumsum(discounts)))
    recall, ndcg = np.zeros(len(ks)), np.zeros(len(ks))

    progress = tqdm(users, desc=f"{report.label}: ранжирование", unit="польз.", disable=not report.enabled)
    for row, user in enumerate(progress):
        truth = relevant_items[relevant_offsets[row]:relevant_offsets[row + 1]]
        window = slice(left[row], right[row])
        seen = seen_items[window]
        candidates = sample_candidates(rng, catalog_size, seen, truth, negative_samples)
        positive_items = seen[positive_history[window]]
        scores = score(user, positive_items, candidates).astype(np.float64, copy=False)
        if not np.isfinite(scores).all():
            raise ValueError("Модель вернула NaN или бесконечные оценки")
        # При равных оценках сначала идут товары с меньшим индексом.
        top = candidates[np.lexsort((candidates, -scores))[:max_rank]]
        best_rank_by_item[top] = np.minimum(best_rank_by_item[top], ranks[:top.size])

        hits = np.isin(top, truth)
        last_rank_indices = np.minimum(cutoffs, top.size) - 1
        recall += hits.cumsum()[last_rank_indices] / truth.size
        dcg = (hits * discounts[:top.size]).cumsum()[last_rank_indices]
        ndcg += dcg / ideal_dcg[np.minimum(cutoffs, truth.size)]

    metrics = {}
    for name, totals in (("Recall", recall), ("NDCG", ndcg)):
        metrics.update({f"{name}@{k}": float(total / user_count) for k, total in zip(ks, totals)})
    for k in ks:
        covered = np.count_nonzero(best_rank_by_item <= min(k, max_rank))
        metrics[f"Coverage@{k}"] = covered / catalog_size
    return user_count, metrics


def ranking_options(ks: Iterable[int], negative_samples: int, seed: int) -> list[int]:
    """Проверить параметры сэмплинга и вернуть отсортированные уникальные значения K."""
    ks = tuple(ks)
    if not ks or any(type(k) is not int or not 1 <= k <= np.iinfo(np.int64).max for k in ks):
        raise ValueError("Укажите положительные целые K")
    if type(negative_samples) is not int or negative_samples <= 0 or type(seed) is not int or seed < 0:
        raise ValueError("negative_samples должен быть положительным целым, seed — неотрицательным целым")
    return sorted(set(ks))
