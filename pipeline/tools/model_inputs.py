"""Подготовка словарей, положительных пар и CSR из выбранного корпуса."""

from .artifacts import input_version, materialize
from .files import read_json


MODEL_INPUT_VERSION = 2
MODEL_MODES = ("train", "final")


def check_mode(mode):
    if mode not in MODEL_MODES:
        raise ValueError(f"mode должен быть одним из {', '.join(MODEL_MODES)}")


def local_train_path(train):
    from pipeline.split import SPLIT_VERSION

    path = train.resolve()
    manifest = read_json(path.parent / "manifest.json")
    recipe = manifest.get("recipe")
    if isinstance(recipe, dict) and "events" in recipe:
        if recipe.get("version") != SPLIT_VERSION:
            raise ValueError(f"{path}: нужен train из трёхчастного split. Повторно запустите pipeline.split.")
        if path.name != "train.parquet":
            raise ValueError(f"{path}: для подготовки входов нужен train.parquet")
    return path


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


def build_model(dataset, training_inputs, threshold, *, model, mode, output, writer, version, publish=False):
    import polars as pl

    inputs = {}
    versions = {}
    for part, path in training_inputs.items():
        source, signature, input_recipe = input_version(path, "split")
        inputs[source] = signature
        versions[part] = input_recipe

    def build(work):
        paths = list(inputs)
        events = pl.scan_parquet(paths[0] if mode == "train" else paths)
        axes = write_axes(events, work)
        pairs = events.filter(pl.col("rating") >= threshold).select("user_id", "item_id").unique()
        writer(pairs, axes, work / output)

    recipe = {"version": version, "pair_rules": MODEL_INPUT_VERSION, "mode": mode,
              "inputs": versions, "min_rating": float(threshold), "polars": pl.__version__}
    return materialize(dataset.root / "model_inputs" / model / mode, dataset.name, recipe,
                       ("users.parquet", "items.parquet", output), build, inputs,
                       publish=publish, label=f"{model}/{mode}")


def prepare_model(config_path, *, model, train=None, mode="train", min_rating=None, model_config=None):
    from pipeline import api
    from pipeline.split import published_split
    from .configs import load_dataset

    dataset = load_dataset(config_path)
    source = published_split(dataset) if train is None else train
    stage = getattr(api, model)
    return stage(source, dataset=dataset, mode=mode, min_rating=min_rating,
                 model_config=model_config, publish=True).data.parent
