"""Подготовка словарей, положительных пар и CSR из train."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
import polars as pl
from numpy.typing import NDArray

from pipeline.split import Partition, Split, training_inputs, training_mode

from .artifacts import _Progress, materialize
from .configs import DatasetRef, load_dataset, rating_threshold


MODEL_INPUT_VERSION = 2
ItemIndices = NDArray[np.integer[Any]]
Scorer = Callable[[int | np.integer[Any], ItemIndices, ItemIndices], NDArray[Any]]


@dataclass(frozen=True)
class ModelInput:
    data: Path
    min_rating: int | float

    @property
    def users(self: Self) -> Path:
        """Вернуть путь к словарю пользователей из комплекта."""
        return self.data.with_name("users.parquet")

    @property
    def items(self: Self) -> Path:
        """Вернуть путь к словарю товаров из комплекта."""
        return self.data.with_name("items.parquet")


def axis(events: pl.LazyFrame, entity: str) -> pl.LazyFrame:
    """Построить отсортированный словарь ID. Индекс совпадает с позицией в матрице."""
    column = f"{entity}_id"
    index = f"{entity}_idx"
    return events.select(column).unique().sort(column).with_row_index(index).select(column, index)


def write_axes(train: pl.LazyFrame, work: Path) -> dict[str, pl.LazyFrame]:
    """Записать словари пользователей и товаров и вернуть ленивые таблицы для связывания пар."""
    axes = {}
    for entity in ("user", "item"):
        path = work / f"{entity}s.parquet"
        axis(train, entity).sink_parquet(path, engine="streaming")
        axes[entity] = pl.scan_parquet(path)
    return axes


def write_csr(
    pairs: pl.LazyFrame, axes: Mapping[str, pl.LazyFrame], output: Path, *, row: str, col: str, dtype: str,
) -> None:
    """Сохранить CSR положительных пар с осями и типом данных выбранной модели."""
    from scipy.sparse import csr_matrix, save_npz

    row_index, col_index = f"{row}_idx", f"{col}_idx"
    coordinates = (
        pairs.join(axes[row], on=f"{row}_id").join(axes[col], on=f"{col}_id")
        .select(row_index, col_index).collect(engine="streaming")
    )
    shape = tuple(axes[axis].select(pl.len()).collect().item() for axis in (row, col))
    matrix = csr_matrix(
        (np.ones(coordinates.height, dtype=dtype),
         (coordinates[row_index].to_numpy(), coordinates[col_index].to_numpy())),
        shape=shape,
    )
    save_npz(output, matrix, compressed=False)


def build_model(
    source: Split | Path | str | None = None, *, dataset: DatasetRef | None = None,
    min_rating: int | float | None = None, publish: bool = False, partition: Partition = "validation",
    model: str, output: str, writer: Callable[[pl.LazyFrame, dict[str, pl.LazyFrame], Path], None],
) -> ModelInput:
    """Подготовить словари и модельный файл из обучающей части выбранного разбиения."""
    config = load_dataset(dataset, upstream=source.dataset if isinstance(source, Split) else None)
    threshold = rating_threshold(config.options, min_rating)
    mode = training_mode(partition)
    inputs = training_inputs(source, config, partition)

    def build(work: Path, _report: _Progress) -> None:
        """Записать словари и модельный файл при промахе кэша."""
        paths = [path for path, _, _ in inputs.values()]
        events = pl.scan_parquet(paths[0] if len(paths) == 1 else paths)
        axes = write_axes(events, work)
        pairs = events.filter(pl.col("rating") >= threshold).select("user_id", "item_id").unique()
        writer(pairs, axes, work / output)

    recipe = {"version": 1, "pair_rules": MODEL_INPUT_VERSION, "mode": mode,
              "inputs": {name: version for name, (_, _, version) in inputs.items()},
              "min_rating": float(threshold), "polars": pl.__version__}
    folder = materialize(config.root / "model_inputs" / model / mode, config.name, recipe,
                         ("users.parquet", "items.parquet", output), build,
                         {path: signature for path, signature, _ in inputs.values()},
                         publish=publish, label=f"{model}/{mode}")
    return ModelInput(folder / output, threshold)
