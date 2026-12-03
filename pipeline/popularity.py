"""Посчитать популярность товаров по положительным парам обучающего корпуса."""

import sys
from functools import partial
from pathlib import Path

if not __package__:  # python pipeline/popularity.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import polars as pl

from pipeline.tools.cli import run_cli
from pipeline.tools.model_inputs import build_model, prepare_model


def write_popularity(pairs, axes, output):
    counts = pairs.group_by("item_id").agg(pl.len().alias("popularity"))
    (
        axes["item"].join(counts, on="item_id", how="left", maintain_order="left")
        .select("item_id", pl.col("popularity").fill_null(0))
        .sink_parquet(output, engine="streaming")
    )


OUTPUT = "popularity.parquet"
build_input = partial(build_model, version=1, model="popularity", output=OUTPUT, writer=write_popularity)
prepare = partial(prepare_model, model="popularity")


if __name__ == "__main__":
    raise SystemExit(run_cli(__doc__, prepare, model="popularity", input_arg="train"))
