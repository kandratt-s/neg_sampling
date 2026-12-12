"""Общая подготовка корпуса, координат и пользователей одного окна в памяти."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

from pipeline.datasets import Dataset
from pipeline.ranking import RankingData
from pipeline.split import Partition, Split
from pipeline.tools.progress import Progress


@dataclass(frozen=True)
class Fold:
    dataset: Dataset
    partition: Partition
    axes: dict[str, pl.DataFrame]
    pairs: pl.DataFrame
    ranking: RankingData

    def matrix(self, *, transpose: bool = False) -> csr_matrix:
        rows, cols = (self.pairs[col].to_numpy() for col in ("user_idx", "item_idx"))
        shape = self.ranking.shape
        if transpose:
            return csr_matrix((np.ones(len(rows), dtype=bool), (cols, rows)), shape=shape[::-1])
        return csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=shape)


def training_corpus(
    frames: Sequence[pl.DataFrame], core_n: int, threshold: float,
) -> tuple[pl.LazyFrame, pl.DataFrame]:
    """Пронумеровать каталог один раз и отобрать только его события."""
    events = pl.concat([frame.lazy() for frame in frames])
    catalog = events.select("item_id").unique() if core_n == 1 else (
        events.group_by("item_id").agg(pl.col("user_id").n_unique().alias("users"))
        .filter(pl.col("users") >= core_n).select("item_id")
    )
    items = _number(catalog, "item")
    train = (
        events.join(items.lazy(), on="item_id")
        .select("user_id", "item_idx", (pl.col("rating") >= threshold).alias("positive"))
        .collect(engine="streaming")
    )
    return train.lazy(), items


def _number(ids: pl.LazyFrame, name: str) -> pl.DataFrame:
    column, index = f"{name}_id", f"{name}_idx"
    return (
        ids.sort(column).with_row_index(index)
        .select(column, index).collect(engine="streaming")
    )


def build_axes(train: pl.LazyFrame, items: pl.DataFrame) -> dict[str, pl.DataFrame]:
    users = _number(train.select("user_id").unique(), "user")
    return {"user": users, "item": items}


def positive_pairs(events: pl.LazyFrame, axes: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
    """Каждая положительная пара даёт ровно одну координату матрицы."""
    return (
        events.filter("positive")
        .select("user_id", "item_idx").unique()
        .join(axes["user"].lazy(), on="user_id")
        .select("user_idx", "item_idx").collect(engine="streaming")
    )


def evaluation_data(
    train: pl.LazyFrame, holdout: pl.DataFrame, threshold: int | float, axes: Mapping[str, pl.DataFrame],
) -> RankingData:
    """Привязать всех пользователей фолда к словарям обучающего корпуса."""
    items, users = axes["item"], axes["user"]
    cohort = (
        holdout.select("user_id").unique().sort("user_id").with_row_index("row")
        .join(users, on="user_id", how="left", maintain_order="left")
    )
    rows = cohort.select("user_id", "row")
    history = (
        train.join(rows.lazy(), on="user_id")
        .group_by("row", "item_idx")
        .agg(pl.col("positive").any())
        .collect(engine="streaming")
    )
    positives = holdout.filter(pl.col("rating") >= threshold).select("user_id", "item_id").unique()
    relevant = (
        positives.join(rows, on="user_id").join(items, on="item_id")
        .join(history.select("row", "item_idx"), on=("row", "item_idx"), how="anti")
    )

    def matrix(pairs: pl.DataFrame) -> csr_matrix:
        return csr_matrix((np.ones(pairs.height, dtype=np.float32), (pairs["row"], pairs["item_idx"])),
                          shape=(cohort.height, items.height))

    return RankingData(
        shape=(users.height, items.height),
        users=cohort["user_idx"].cast(pl.Int64).fill_null(-1).to_numpy(),
        seen=matrix(history),
        positive=matrix(history.filter("positive")),
        relevant=matrix(relevant),
        positive_pairs=positives.height,
        user_ids=cohort["user_id"].cast(pl.String),
    )


def prepare_fold(source: Split, partition: Partition, *, progress: bool = False) -> Fold:
    """Фильтр по товарам для validation видит только train. Для test добавляется validation."""
    frames, holdout = source.window(partition)
    dataset = source.dataset
    threshold = dataset.rating_threshold()
    report = Progress(f"{dataset.name}/{partition}", progress)
    history = sum(frame.height for frame in frames)
    with report.step(f"[1/4] Отбор товаров по {dataset.core_n}-core · {history:,} отзывов в истории"):
        events, items = training_corpus(frames, dataset.core_n, threshold)
    with report.step(f"[2/4] Нумерация пользователей · в каталоге {items.height:,} товаров"):
        axes = build_axes(events, items)
    with report.step(f"[3/4] Положительные пары · {axes['user'].height:,} пользователей · оценка ≥ {threshold}"):
        pairs = positive_pairs(events, axes)
    with report.step(f"[4/4] История и цели для оценки · {holdout.height:,} отзывов в {partition}"):
        ranking = evaluation_data(events, holdout, threshold, axes)
    report(f"Готово · пар для обучения {pairs.height:,} · пользователей для оценки {len(ranking.users):,} "
           f"· доступных целей {ranking.relevant.nnz:,}")
    return Fold(dataset, partition, axes, pairs, ranking)
