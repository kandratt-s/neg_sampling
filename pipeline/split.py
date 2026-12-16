"""Глобальный k-core и разбиение событий категории по времени."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl

from pipeline.datasets import Dataset
from pipeline.tools.progress import Progress


PARTS = ("train", "validation", "test")
Partition = Literal["validation", "test"]


@dataclass(frozen=True)
class Split:
    dataset: Dataset
    train: pl.DataFrame
    validation: pl.DataFrame
    test: pl.DataFrame

    @property
    def settings(self) -> dict:
        return protocol(self.dataset) | {
            "validation_start": self.validation["timestamp"].min(),
            "test_start": self.test["timestamp"].min(),
        }

    def window(self, partition: Partition) -> tuple[tuple[pl.DataFrame, ...], pl.DataFrame]:
        """Вернуть доступную историю и следующую за ней часть для оценки."""
        if partition == "validation":
            return (self.train,), self.validation
        if partition == "test":
            return (self.train, self.validation), self.test
        raise ValueError(f"Неизвестная часть оценки: {partition!r}")


def protocol(dataset: Dataset) -> dict:
    return {"dataset": dataset.name, "split_method": "global_user_item_core_time_80_10_10",
            "reviews_sha256": dataset.reviews.sha256 if dataset.reviews else None,
            "core_n": dataset.core_n, "min_rating": dataset.rating_threshold()}


def global_core(events: pl.DataFrame, n: int, report: Progress) -> pl.DataFrame:
    """Считать разные связи, сохраняя все отзывы между оставшимися вершинами."""
    if n == 1 or events.is_empty():
        return events
    # Два кода UInt32 помещаются в один ключ. Сортируем только ключи, без текстов ID.
    users, items = (events[col].cast(pl.Categorical).to_physical().to_numpy()
                    for col in ("user_id", "item_id"))
    pairs = np.unique((users.astype(np.uint64) << 32) | items)
    u = (pairs >> 32).astype(np.uint32)
    i = pairs.astype(np.uint32)
    del pairs

    user_count, item_count = int(users.max()) + 1, int(items.max()) + 1
    while True:
        active_users = np.bincount(u, minlength=user_count) >= n
        active_items = np.bincount(i, minlength=item_count) >= n
        keep = active_users[u] & active_items[i]
        if keep.all():
            return events.filter(active_users[users] & active_items[items])
        u, i = u[keep], i[keep]
        report(f"{n}-core · осталось {len(u):,} уникальных пар")


def temporal_split(events: pl.DataFrame, dataset: Dataset) -> Split:
    """Ближайшие к 80% и 90% границы между разными моментами времени."""
    ordered = events.sort("timestamp", maintain_order=True)
    times = ordered["timestamp"].to_numpy()
    cuts = np.flatnonzero(times[1:] != times[:-1]) + 1
    if len(cuts) < 2:
        raise ValueError(f"{dataset.name}: после {dataset.core_n}-core нужны минимум три разные метки времени")

    # Оставляем хотя бы одну группу событий в каждой части.
    first = int(np.argmin(np.abs(cuts[:-1] - len(times) * 0.8)))
    validation = int(cuts[first])
    remaining = cuts[first + 1:]
    test = int(remaining[np.argmin(np.abs(remaining - len(times) * 0.9))])
    return Split(dataset, ordered[:validation], ordered[validation:test], ordered[test:])


def split(events: pl.DataFrame, dataset: Dataset, folder: Path, *, progress: bool = False) -> Split:
    report = Progress(dataset.name, progress)
    with report.step(f"Глобальный {dataset.core_n}-core · {events.height:,} валидных отзывов"):
        events = global_core(events, dataset.core_n, report)
    with report.step(f"Разбиение по времени 80/10/10 · {events.height:,} отзывов"):
        parts = temporal_split(events, dataset)
    settings = json.dumps(parts.settings)
    folder.mkdir(parents=True, exist_ok=True)
    for number, part in enumerate(PARTS, 1):
        frame = getattr(parts, part)
        with report.step(f"[{number}/{len(PARTS)}] Запись {part}.parquet"):
            frame.lazy().with_columns(pl.col("user_id", "item_id").cast(pl.String)).sink_parquet(
                folder / f"{part}.parquet", engine="streaming",
                metadata={"split": settings, "part": part},
            )
        report(f"{part}.parquet · записано {frame.height:,} строк ({frame.height / events.height:.2%})")
    return parts


def read_split(dataset: Dataset) -> Split:
    """Открыть только согласованный комплект с теми же данными и границами."""
    expected = protocol(dataset)
    frames = {}
    for part in PARTS:
        path = dataset.folder / f"{part}.parquet"
        metadata = pl.read_parquet_metadata(path)
        settings = json.loads(metadata.get("split", "{}"))
        if metadata.get("part") != part or not isinstance(settings, dict) or not expected.items() <= settings.items():
            raise ValueError(f"Разбиение не соответствует настройкам датасета: {path}")
        expected = settings
        frames[part] = (
            pl.scan_parquet(path)
            .with_columns(pl.col("user_id", "item_id").cast(pl.Categorical))
            .collect(engine="streaming")
        )
    parts = Split(dataset, **frames)
    if parts.settings != expected:
        raise ValueError("Границы разбиения не соответствуют данным")
    return parts
