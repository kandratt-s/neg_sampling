"""Подготовка словарей, положительных пар и CSR из train."""

from .artifacts import input_version, latest, materialize
from .cli import read_config


MODEL_INPUT_VERSION = 1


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


def prepare_model(config_path, *, model, output, writer, version, train=None):
    import polars as pl

    root, config = read_config(config_path)
    dataset = config_path.stem
    train = train if train is not None else latest(root / "split", dataset) / "train.parquet"
    source, signature, version_of_train = input_version(train, "split")
    threshold = config["preparation"]["min_rating"]
    if type(threshold) not in (int, float) or not 1 <= threshold <= 5:
        raise ValueError("min_rating должен быть от 1 до 5")

    def build(work):
        events = pl.scan_parquet(source)
        axes = write_axes(events, work)
        pairs = events.filter(pl.col("rating") >= threshold).select("user_id", "item_id").unique()
        writer(pairs, axes, work / output)

    recipe = {"version": version, "pair_rules": MODEL_INPUT_VERSION,
              "train": version_of_train, "min_rating": float(threshold),
              "polars": pl.__version__}
    return materialize(root / "model_inputs" / model, dataset, recipe,
                       ("users.parquet", "items.parquet", output), build, source, signature)
