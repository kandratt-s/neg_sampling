"""Общая подготовка корпуса, координат и пользователей одного окна в памяти."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

from pipeline.datasets import Dataset
from pipeline.ranking import RankingData, evaluation_data
from pipeline.split import Partition, Split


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


def training_corpus(frames: Sequence[pl.DataFrame], core_n: int) -> pl.LazyFrame:
    """Отобрать товары по числу уникальных пользователей обучающего окна."""
    events = pl.concat([frame.lazy() for frame in frames])
    if core_n == 1:
        return events
    items = (
        events.group_by("item_id").agg(pl.col("user_id").n_unique().alias("users"))
        .filter(pl.col("users") >= core_n).select("item_id").collect(engine="streaming")
    )
    return events.join(items.lazy(), on="item_id", how="semi")


def build_axes(train: pl.LazyFrame) -> dict[str, pl.DataFrame]:
    """Пронумеровать пользователей и товары."""
    axes = {}
    for name in ("user", "item"):
        column, index = f"{name}_id", f"{name}_idx"
        axes[name] = (train.select(column).unique().sort(column).with_row_index(index)
                      .select(column, index).collect(engine="streaming"))
    return axes


def prepare_fold(source: Split, partition: Partition) -> Fold:
    """Фильтр по товарам для validation видит только train. Для test добавляется validation."""
    if partition == "validation":
        frames, holdout = [source.train], source.validation
    elif partition == "test":
        frames, holdout = [source.train, source.validation], source.test
    else:
        raise ValueError(f"Неизвестная часть оценки: {partition!r}")
    dataset = source.dataset
    threshold = dataset.rating_threshold()
    events = training_corpus(frames, dataset.core_n)
    axes = build_axes(events)
    pairs = (events.filter(pl.col("rating") >= threshold).select("user_id", "item_id").unique()
             .join(axes["user"].lazy(), on="user_id").join(axes["item"].lazy(), on="item_id")
             .select("user_idx", "item_idx").collect(engine="streaming"))
    ranking = evaluation_data(events, holdout, threshold, axes)
    return Fold(dataset, partition, axes, pairs, ranking)
