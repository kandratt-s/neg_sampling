"""Разделить Parquet событий на train и test по одной границе."""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

if not __package__:  # python pipeline/split.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import polars as pl

from pipeline.tools.artifacts import input_version, latest, materialize
from pipeline.tools.cli import read_config, run_cli


SPLIT_VERSION = 1
SPLIT_FILES = ("train.parquet", "test.parquet")


def cutoff_ms(config, timestamp):
    if timestamp is None:
        date = config.get("preparation", {}).get("test_start")
        if not isinstance(date, datetime) or date.utcoffset() is None:
            raise ValueError("Укажите preparation.test_start с часовым поясом или --timestamp")
        timestamp = (date - datetime(1970, 1, 1, tzinfo=timezone.utc)) // timedelta(milliseconds=1)
    if type(timestamp) is not int or not -(2**63) <= timestamp < 2**63:
        raise ValueError("Граница должна быть целым временем Unix в миллисекундах (Int64)")
    return timestamp


def write_split(event_path, work, timestamp):
    events = pl.scan_parquet(event_path)
    in_train = pl.col("timestamp") < pl.lit(timestamp, dtype=pl.Int64)
    events.filter(in_train).sink_parquet(work / "train.parquet", engine="streaming")
    events.filter(~in_train).sink_parquet(work / "test.parquet", engine="streaming")


def prepare(config_path, *, events=None, timestamp=None):
    root, config = read_config(config_path)
    dataset = config_path.stem
    events = events if events is not None else latest(root / "transform", dataset) / "events.parquet"
    source, signature, version_of_events = input_version(events, "transform")
    timestamp = cutoff_ms(config, timestamp)
    recipe = {"version": SPLIT_VERSION, "events": version_of_events, "timestamp": timestamp,
              "polars": pl.__version__}
    return materialize(root / "split", dataset, recipe, SPLIT_FILES,
                       lambda work: write_split(source, work, timestamp), source, signature)


if __name__ == "__main__":
    raise SystemExit(run_cli(__doc__, prepare, cutoff=True))
