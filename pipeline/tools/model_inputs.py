"""Подготовка словарей, положительных пар и CSR из train."""

from .artifacts import input_version, latest, materialize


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


def build_model(dataset, train, threshold, *, model, output, writer, version, publish=False):
    import polars as pl

    source, signature, version_of_train = input_version(train, "split")

    def build(work):
        events = pl.scan_parquet(source)
        axes = write_axes(events, work)
        pairs = events.filter(pl.col("rating") >= threshold).select("user_id", "item_id").unique()
        writer(pairs, axes, work / output)

    recipe = {"version": version, "pair_rules": MODEL_INPUT_VERSION,
              "train": version_of_train, "min_rating": float(threshold),
              "polars": pl.__version__}
    return materialize(dataset.root / "model_inputs" / model, dataset.name, recipe,
                       ("users.parquet", "items.parquet", output), build, source, signature,
                       publish=publish)


def prepare_model(config_path, *, model, train=None, min_rating=None, model_config=None):
    from pipeline import api
    from .configs import load_dataset

    dataset = load_dataset(config_path)
    if train is None:
        train = latest(dataset.root / "split", dataset.name) / "train.parquet"
    stage = getattr(api, model)
    return stage(train, dataset=dataset, min_rating=min_rating,
                 model_config=model_config, publish=True).data.parent
