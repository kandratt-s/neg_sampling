"""Сохранить валидные отзывы как Parquet событий."""

import sys
from pathlib import Path

if not __package__:  # python pipeline/transform.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import polars as pl

from pipeline.tools.artifacts import input_version, materialize
from pipeline.tools.cli import run_cli
from pipeline.tools.results import Downloaded, Events, dataset_for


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


def transform(source=None, *, dataset=None, publish=False):
    """Сохранить отзывы из Downloaded, локального JSONL или пути из TOML."""
    config = dataset_for(source, dataset)
    if source is None:
        from pipeline.download import raw_path

        source = raw_path(config.root, config.options["reviews"]["path"])
    downloaded = source if isinstance(source, Downloaded) else None
    raw = downloaded.reviews if downloaded is not None else Path(source)
    raw, signature, version_of_raw = input_version(raw, "download")
    if downloaded is not None and signature != downloaded.review_signature:
        raise RuntimeError(f"Исходник изменился после download: {raw}")
    recipe = {"version": EVENTS_VERSION, "reviews": version_of_raw, "polars": pl.__version__}
    folder = materialize(config.root / "transform", config.name, recipe, ("events.parquet",),
                         lambda work: write_events(raw, work), {raw: signature}, publish=publish)
    return Events(config, folder / "events.parquet")


if __name__ == "__main__":
    raise SystemExit(run_cli(__doc__, transform, input_arg="raw"))
