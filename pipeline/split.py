"""Временные части. Сохраняются все события, включая холодных пользователей."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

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

    def window(self, partition: Partition) -> tuple[tuple[pl.DataFrame, ...], pl.DataFrame]:
        """Вернуть доступную историю и следующую за ней часть для оценки."""
        if partition == "validation":
            return (self.train,), self.validation
        if partition == "test":
            return (self.train, self.validation), self.test
        raise ValueError(f"Неизвестная часть оценки: {partition!r}")


def protocol(dataset: Dataset) -> dict:
    validation, test = dataset.split_boundaries()
    return {"dataset": dataset.name, "validation_start": validation, "test_start": test,
            "reviews_sha256": dataset.reviews.sha256 if dataset.reviews else None,
            "core_n": dataset.core_n, "min_rating": dataset.rating_threshold()}


def split(events: pl.DataFrame, dataset: Dataset, folder: Path, *, progress: bool = False) -> Split:
    """Сразу записать три непересекающиеся части с исходными строковыми ID."""
    settings = protocol(dataset)
    validation, test = settings["validation_start"], settings["test_start"]
    timestamp = pl.col("timestamp")
    predicates = {
        "train": timestamp < validation,
        "validation": (timestamp >= validation) & (timestamp < test),
        "test": timestamp >= test,
    }
    frames = {}
    folder.mkdir(parents=True, exist_ok=True)
    report = Progress(dataset.name, progress)
    report(f"Разбиение · {events.height:,} валидных отзывов")
    for number, (part, predicate) in enumerate(predicates.items(), 1):
        with report.step(f"[{number}/{len(predicates)}] Отбор и запись {part}.parquet"):
            frame = events.filter(predicate)
            frame.lazy().with_columns(pl.col("user_id", "item_id").cast(pl.String)).sink_parquet(
                folder / f"{part}.parquet", engine="streaming",
                metadata={"split": json.dumps(settings), "part": part},
            )
        report(f"{part}.parquet · записано {frame.height:,} строк")
        frames[part] = frame
    return Split(dataset, **frames)


def read_split(dataset: Dataset) -> Split:
    """Открыть только согласованный комплект с теми же данными и границами."""
    settings = protocol(dataset)
    frames = {}
    for part in PARTS:
        path = dataset.folder / f"{part}.parquet"
        metadata = pl.read_parquet_metadata(path)
        if metadata.get("part") != part or json.loads(metadata.get("split", "null")) != settings:
            raise ValueError(f"Разбиение не соответствует настройкам датасета: {path}")
        frames[part] = (
            pl.scan_parquet(path)
            .with_columns(pl.col("user_id", "item_id").cast(pl.Categorical))
            .collect(engine="streaming")
        )
    return Split(dataset, **frames)
