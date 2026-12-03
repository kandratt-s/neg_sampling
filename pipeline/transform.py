"""Сохранить валидные отзывы как Parquet событий."""

import sys
from pathlib import Path

if not __package__:  # python pipeline/transform.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import polars as pl

from pipeline.download import raw_path
from pipeline.tools.artifacts import input_version, materialize
from pipeline.tools.cli import read_config, run_cli


EVENTS_VERSION = 1
EVENT_SCHEMA = {
    "user_id": pl.String,
    "item_id": pl.String,
    "rating": pl.Float64,
    "timestamp": pl.Int64,
}
REVIEW_SCHEMA = {("parent_asin" if name == "item_id" else name): dtype
                 for name, dtype in EVENT_SCHEMA.items()}


def write_events(raw, work):
    (
        pl.scan_ndjson(raw, schema=REVIEW_SCHEMA)
        .filter(
            pl.col("user_id") != "",
            pl.col("parent_asin") != "",
            pl.col("timestamp").is_not_null(),
            pl.col("rating").is_between(1, 5),
        )
        .rename({"parent_asin": "item_id"})
        .select(*EVENT_SCHEMA)
        .sink_parquet(work / "events.parquet", engine="streaming")
    )


def prepare(config_path, *, raw=None):
    root, config = read_config(config_path)
    raw = raw if raw is not None else raw_path(root, config["reviews"]["path"])
    source, signature, version_of_raw = input_version(raw, "download")
    recipe = {"version": EVENTS_VERSION, "reviews": version_of_raw, "polars": pl.__version__}
    return materialize(root / "transform", config_path.stem, recipe, ("events.parquet",),
                       lambda work: write_events(source, work), source, signature)


if __name__ == "__main__":
    raise SystemExit(run_cli(__doc__, prepare))
