"""Разделить Parquet событий на train, validation и test по двум временным границам."""

import sys
from pathlib import Path

if not __package__:  # python pipeline/split.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import polars as pl

from pipeline.tools.artifacts import input_version, latest, materialize
from pipeline.tools.cli import run_cli
from pipeline.tools.configs import split_boundaries
from pipeline.tools.files import read_json
from pipeline.tools.results import Events, Split, dataset_for
from pipeline.transform import EVENT_SCHEMA


SPLIT_VERSION = 2
SPLIT_FILES = ("train.parquet", "validation.parquet", "test.parquet")


def write_split(event_path, work, validation_start, test_start):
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


def split(source=None, *, dataset=None, validation_start=None, test_start=None, timestamp=None, publish=False):
    """Разбить Events, локальный или опубликованный Parquet по двум границам в Unix-миллисекундах."""
    config = dataset_for(source, dataset)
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
                         lambda work: write_split(events, work, validation_start, test_start),
                         {events: signature}, publish=publish)
    train, validation, test = (folder / name for name in SPLIT_FILES)
    return Split(config, train, validation, test, validation_start, test_start)


def train_path(source, dataset):
    """Взять train из Split, явного пути или опубликованного разбиения."""
    if isinstance(source, Split):
        return source.train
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
    return path


if __name__ == "__main__":
    raise SystemExit(run_cli(__doc__, split, cutoff=True, input_arg="events"))
