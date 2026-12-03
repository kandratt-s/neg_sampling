"""Подготовка словарей, положительных пар и CSR из train."""

from .artifacts import input_version, materialize
from .configs import rating_threshold
from .results import ModelInput, dataset_for


MODEL_INPUT_VERSION = 2


def write_axes(train, work):
    import polars as pl

    axes = {}
    for entity in ("user", "item"):
        column = f"{entity}_id"
        path = work / f"{entity}s.parquet"
        (
            train.select(column).unique().sort(column)
            .with_row_index(f"{entity}_idx")
            .select(column, f"{entity}_idx")
            .sink_parquet(path, engine="streaming")
        )
        axes[entity] = pl.scan_parquet(path)
    return axes


def write_csr(pairs, axes, output, *, row, col, dtype):
    import numpy as np
    import polars as pl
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


def build_model(source=None, *, dataset=None, min_rating=None, publish=False, model, output, writer):
    """Подготовить словари и модельный файл из одной версии train."""
    import polars as pl
    from pipeline.split import train_path

    config = dataset_for(source, dataset)
    threshold = rating_threshold(config.options, min_rating)
    train, signature, version_of_train = input_version(train_path(source, config), "split")

    def build(work):
        events = pl.scan_parquet(train)
        axes = write_axes(events, work)
        pairs = events.filter(pl.col("rating") >= threshold).select("user_id", "item_id").unique()
        writer(pairs, axes, work / output)

    # Метка и путь train сохраняют совместимость с уже подготовленным кэшем.
    recipe = {"version": 1, "pair_rules": MODEL_INPUT_VERSION, "mode": "train",
              "inputs": {"train": version_of_train}, "min_rating": float(threshold), "polars": pl.__version__}
    folder = materialize(config.root / "model_inputs" / model / "train", config.name, recipe,
                         ("users.parquet", "items.parquet", output), build, {train: signature},
                         publish=publish, label=f"{model}/train")
    return ModelInput(folder / output, threshold)
