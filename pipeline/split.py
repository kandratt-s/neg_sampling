"""Разделить Parquet событий на train, validation и test по двум временным границам."""

import sys
from pathlib import Path

if not __package__:  # python pipeline/split.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import polars as pl

from pipeline.tools.artifacts import input_version, latest, materialize
from pipeline.tools.cli import run_cli
from pipeline.tools.configs import load_dataset, split_boundaries
from pipeline.tools.files import read_json
from pipeline.tools.results import Split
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


def build_split(dataset, events, validation_start, test_start, *, publish=False):
    source, signature, version_of_events = input_version(events, "transform")
    recipe = {"version": SPLIT_VERSION, "events": version_of_events,
              "validation_start": validation_start, "test_start": test_start, "timestamp": test_start,
              "polars": pl.__version__}
    return materialize(dataset.root / "split", dataset.name, recipe, SPLIT_FILES,
                       lambda work: write_split(source, work, validation_start, test_start),
                       {source: signature}, publish=publish)


def split_result(dataset, folder, validation_start, test_start, *, from_dataset=False):
    train, validation, test = (folder / name for name in SPLIT_FILES)
    return Split(dataset, train, validation, test, validation_start, test_start, from_dataset)


def published_split(dataset):
    folder = latest(dataset.root / "split", dataset.name).resolve()
    if not folder.is_dir():
        raise FileNotFoundError(f"Нет входного файла: {folder / 'train.parquet'}. Сначала запустите pipeline.split.")
    manifest = read_json(folder / "manifest.json")
    recipe, files = manifest.get("recipe"), manifest.get("files")
    if (not isinstance(recipe, dict) or recipe.get("version") != SPLIT_VERSION
            or not isinstance(files, dict) or set(files) != set(SPLIT_FILES)):
        raise ValueError(f"{folder}: нужен трёхчастный split. Повторно запустите pipeline.split.")
    bounds = split_boundaries({}, validation_start=recipe.get("validation_start"), test_start=recipe.get("test_start"))
    return split_result(dataset, folder, *bounds)


def prepare(config_path, *, events=None, validation_start=None, test_start=None, timestamp=None):
    from pipeline.api import split

    dataset = load_dataset(config_path)
    if events is None:
        events = latest(dataset.root / "transform", dataset.name) / "events.parquet"
    return split(events, dataset=dataset, validation_start=validation_start, test_start=test_start,
                 timestamp=timestamp, publish=True).train.parent


if __name__ == "__main__":
    raise SystemExit(run_cli(__doc__, prepare, cutoff=True, input_arg="events"))
