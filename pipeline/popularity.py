"""Посчитать популярность товаров по положительным парам обучающего корпуса."""

import sys
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any

if not __package__:  # python pipeline/popularity.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import polars as pl
from numpy.typing import NDArray

from pipeline.tools.artifacts import _Progress
from pipeline.tools.cli import run_cli
from pipeline.tools.model_inputs import Scorer, build_model


def write_popularity(pairs: pl.LazyFrame, axes: Mapping[str, pl.LazyFrame], output: Path) -> None:
    """Посчитать положительные пары по товарам и записать их в Parquet.

    Сохранить порядок обучающего каталога и записать ноль для товаров без положительных пар.
    """
    counts = pairs.group_by("item_id").agg(pl.len().alias("popularity"))
    (
        axes["item"].join(counts, on="item_id", how="left", maintain_order="left")
        .select("item_id", pl.col("popularity").fill_null(0))
        .sink_parquet(output, engine="streaming")
    )


DEFAULTS = {}
OUTPUT = "popularity.parquet"
# Общая подготовка передаёт положительные пары в счётчик популярности.
prepare = partial(build_model, model="popularity", output=OUTPUT, writer=write_popularity)


def fit(path: Path, params: Mapping[str, Any], report: _Progress) -> dict[str, NDArray[Any]]:
    """Прочитать подготовленные счётчики в порядке индексов обучающего каталога."""
    report("чтение счётчиков Popularity")
    return {"popularity": pl.read_parquet(path, columns=["popularity"])["popularity"].to_numpy()}


def scorer(arrays: Mapping[str, NDArray[Any]], shape: tuple[int, int]) -> Scorer:
    """Проверить размер каталога и вернуть функцию, выдающую счётчик каждого кандидата."""
    popularity = arrays["popularity"]
    if popularity.shape != (shape[1],):
        raise ValueError("Размер сохранённых счётчиков не совпадает с каталогом")
    return lambda user, history, candidates: popularity[candidates]


if __name__ == "__main__":
    raise SystemExit(run_cli(__doc__, prepare, min_rating=True, input_arg="train", partition=True))
