"""Разделить Parquet событий на train, validation и test по двум временным границам."""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

if not __package__:  # python pipeline/split.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import polars as pl

from pipeline.tools.artifacts import VersionedInput, input_version, latest, materialize
from pipeline.tools.cli import run_cli
from pipeline.tools.configs import DatasetConfig, DatasetRef, load_dataset, split_boundaries
from pipeline.tools.files import read_json
from pipeline.transform import EVENT_SCHEMA, Events


SPLIT_VERSION = 2
SPLIT_FILES = ("train.parquet", "validation.parquet", "test.parquet")
Partition = Literal["validation", "test"]


@dataclass(frozen=True)
class Split:
    dataset: DatasetConfig
    train: Path
    validation: Path
    test: Path
    validation_start: int
    test_start: int


def write_split(event_path: Path, work: Path, validation_start: int, test_start: int) -> None:
    """Записать train, validation и test в отдельные Parquet по времени событий.

    Событие на границе попадает в начинающуюся часть. Схема и кратность строк сохраняются.
    """
    events = pl.scan_parquet(event_path).select(*EVENT_SCHEMA)
    timestamp = pl.col("timestamp")
    validation_start = pl.lit(validation_start, dtype=pl.Int64)
    test_start = pl.lit(test_start, dtype=pl.Int64)
    parts = (
        timestamp < validation_start,
        (timestamp >= validation_start) & (timestamp < test_start),
        timestamp >= test_start,
    )
    for name, predicate in zip(SPLIT_FILES, parts):
        events.filter(predicate).sink_parquet(work / name, engine="streaming")


def split(
    source: Events | Path | str | None = None, *, dataset: DatasetRef | None = None,
    validation_start: int | None = None, test_start: int | None = None, timestamp: int | None = None,
    publish: bool = False,
) -> Split:
    """Разбить Parquet событий по двум границам в Unix-миллисекундах.

    Границы берутся из аргументов или TOML. source принимает Events, путь к Parquet
    или None для опубликованных событий. Вернуть пути к трём частям и фактические границы.
    """
    config = load_dataset(dataset, upstream=source.dataset if isinstance(source, Events) else None)
    validation_start, test_start = split_boundaries(config.options, validation_start=validation_start,
                                                    test_start=test_start, timestamp=timestamp)
    if source is None:
        source = latest(config.root / "transform", config.name) / "events.parquet"
    events = source.events if isinstance(source, Events) else Path(source)
    events, signature, version_of_events = input_version(events, "transform")
    recipe = {"version": SPLIT_VERSION, "events": version_of_events,
              "validation_start": validation_start, "test_start": test_start, "timestamp": test_start,
              "polars": pl.__version__}
    folder = materialize(config.root / "split", config.name, recipe, SPLIT_FILES,
                         lambda work, _report: write_split(events, work, validation_start, test_start),
                         {events: signature}, publish=publish)
    train, validation, test = (folder / name for name in SPLIT_FILES)
    return Split(config, train, validation, test, validation_start, test_start)


def _train_file(source: Path | str | None, dataset: DatasetConfig) -> tuple[Path, Any]:
    """Вернуть путь к train и рецепт разбиения, если он есть."""
    published = source is None
    if published:
        source = latest(dataset.root / "split", dataset.name) / "train.parquet"
    path = Path(source).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Нет входного файла: {path}. Сначала запустите pipeline.split.")
    manifest = read_json(path.parent / "manifest.json")
    recipe = manifest.get("recipe", {})
    if published or (isinstance(recipe, dict) and "events" in recipe):
        files = manifest.get("files")
        if (not isinstance(recipe, dict) or recipe.get("version") != SPLIT_VERSION
                or not isinstance(files, dict) or set(files) != set(SPLIT_FILES)):
            raise ValueError(f"{path}: нужен train из трёхчастного split. Повторно запустите pipeline.split.")
        if path.name != "train.parquet":
            raise ValueError(f"{path}: для подготовки входов нужен train.parquet")
    return path, recipe


def published_split(dataset: DatasetConfig) -> Split:
    """Получить конкретные пути опубликованного трёхчастного разбиения."""
    train, recipe = _train_file(None, dataset)
    validation_start, test_start = split_boundaries(recipe, validation_start=recipe.get("validation_start"),
                                                    test_start=recipe.get("test_start"))
    return Split(dataset, train, train.with_name("validation.parquet"), train.with_name("test.parquet"),
                 validation_start, test_start)


def training_mode(partition: Partition) -> Literal["train", "train_validation"]:
    """Вернуть имя каталога обучающих артефактов для части оценки.

    validation использует train, test использует train_validation.
    """
    if partition not in ("validation", "test"):
        raise ValueError("partition должен быть validation или test")
    return "train" if partition == "validation" else "train_validation"


def training_inputs(
    source: Split | Path | str | None, dataset: DatasetConfig, partition: Partition,
) -> dict[str, VersionedInput]:
    """Зафиксировать версии только тех частей split, которые идут в обучение."""
    if training_mode(partition) == "train":
        train = source.train if isinstance(source, Split) else _train_file(source, dataset)[0]
        return {"train": input_version(train, "split")}
    if source is None:
        source = published_split(dataset)
    if not isinstance(source, Split):
        raise ValueError("Для оценки на test нужен Split с train и validation")
    return {part: input_version(getattr(source, part), "split") for part in ("train", "validation")}


if __name__ == "__main__":
    raise SystemExit(run_cli(__doc__, split, cutoff=True, input_arg="events"))
