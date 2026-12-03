"""Сохранить валидные отзывы как Parquet событий."""

import sys
from pathlib import Path

if not __package__:  # python pipeline/transform.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import polars as pl

from pipeline.tools.artifacts import input_version, materialize
from pipeline.tools.cli import run_cli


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


def build_events(dataset, raw, *, publish=False, expected_signature=None):
    source, signature, version_of_raw = input_version(raw, "download")
    if expected_signature is not None and signature != expected_signature:
        raise RuntimeError(f"Исходник изменился после download: {source}")
    recipe = {"version": EVENTS_VERSION, "reviews": version_of_raw, "polars": pl.__version__}
    return materialize(dataset.root / "transform", dataset.name, recipe, ("events.parquet",),
                       lambda work: write_events(source, work), {source: signature}, publish=publish)


def prepare(config_path, *, raw=None):
    from pipeline.api import transform
    from pipeline.download import raw_path
    from pipeline.tools.configs import load_dataset

    dataset = load_dataset(config_path)
    if raw is None:
        raw = raw_path(dataset.root, dataset.options["reviews"]["path"])
    return transform(raw, dataset=dataset, publish=True).events.parent


if __name__ == "__main__":
    raise SystemExit(run_cli(__doc__, prepare, input_arg="raw"))
