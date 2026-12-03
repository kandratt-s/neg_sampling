"""Разделить Parquet событий на train и test по одной границе."""

import sys
from pathlib import Path

if not __package__:  # python pipeline/split.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import polars as pl

from pipeline.tools.artifacts import input_version, latest, materialize
from pipeline.tools.cli import run_cli


SPLIT_VERSION = 1
SPLIT_FILES = ("train.parquet", "test.parquet")


def write_split(event_path, work, timestamp):
    events = pl.scan_parquet(event_path)
    in_train = pl.col("timestamp") < pl.lit(timestamp, dtype=pl.Int64)
    events.filter(in_train).sink_parquet(work / "train.parquet", engine="streaming")
    events.filter(~in_train).sink_parquet(work / "test.parquet", engine="streaming")


def build_split(dataset, events, timestamp, *, publish=False):
    source, signature, version_of_events = input_version(events, "transform")
    recipe = {"version": SPLIT_VERSION, "events": version_of_events, "timestamp": timestamp,
              "polars": pl.__version__}
    return materialize(dataset.root / "split", dataset.name, recipe, SPLIT_FILES,
                       lambda work: write_split(source, work, timestamp), source, signature,
                       publish=publish)


def prepare(config_path, *, events=None, timestamp=None):
    from pipeline.api import split
    from pipeline.tools.configs import load_dataset

    dataset = load_dataset(config_path)
    if events is None:
        events = latest(dataset.root / "transform", dataset.name) / "events.parquet"
    return split(events, dataset=dataset, timestamp=timestamp, publish=True).train.parent


if __name__ == "__main__":
    raise SystemExit(run_cli(__doc__, prepare, cutoff=True, input_arg="events"))
