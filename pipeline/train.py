"""Обучить выбранные модели по готовым входам и сохранить параметры в NPZ."""

import json
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

if not __package__:  # python pipeline/train.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from pipeline import als, item_knn, popularity
from pipeline.split import Partition, training_mode
from pipeline.tools.artifacts import _Progress, checked_manifest, latest, materialize
from pipeline.tools.cli import run_cli
from pipeline.tools.configs import DatasetConfig, DatasetRef, load_dataset, rating_threshold
from pipeline.tools.model_inputs import MODEL_INPUT_VERSION, ModelInput


MODEL_STAGES = {"als": als, "item_knn": item_knn, "popularity": popularity}
MODEL_FILE = "model.npz"
TRAIN_VERSION = 1


def model_folder(root: Path, model: str, partition: Partition) -> Path:
    """Разделить артефакты по имени модели и режиму разбиения."""
    return root / model / training_mode(partition)


def training_params(model: str, dataset: DatasetConfig, overrides: dict[str, Any]) -> dict[str, Any]:
    """Проверить параметры после слияния встроенных значений, TOML и аргументов вызова."""
    if model not in MODEL_STAGES:
        raise ValueError(f"Неизвестная модель {model!r}. Доступны: {', '.join(MODEL_STAGES)}")
    defaults = MODEL_STAGES[model].DEFAULTS
    params = defaults | dataset.training_for(model) | overrides
    unknown = params.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"{model}: неизвестные параметры обучения: {', '.join(sorted(unknown))}")
    for name, value in params.items():
        expected = type(defaults[name])
        if expected is float:
            valid = type(value) in (float, int) and 0 <= value < float("inf")
            valid = valid and (value > 0 or name == "regularization")
        elif expected is int:
            minimum = 0 if name in ("num_threads", "random_state") else 1
            valid = type(value) is int and minimum <= value <= np.iinfo(np.int32).max
        else:
            valid = type(value) is expected
        if not valid:
            raise ValueError(f"{model}: недопустимое значение {name}={value!r}")
    return params


def train(
    source: ModelInput | Path | str | None = None, *, dataset: DatasetRef, model: str,
    partition: Partition = "validation", publish: bool = False, progress: bool = False, **overrides: Any,
) -> Path:
    """Обучить модель и вернуть путь к NPZ.

    source принимает ModelInput или путь к его файлу. При None берётся опубликованный комплект.
    """
    dataset = load_dataset(dataset)
    mode = training_mode(partition)
    params = training_params(model, dataset, overrides)
    stage = MODEL_STAGES[model]
    output = stage.OUTPUT
    if isinstance(source, ModelInput):
        source = source.data
    if source is None:
        source = latest(dataset.root / "model_inputs" / model / mode, dataset.name) / output
    data = Path(source).resolve()
    manifest = checked_manifest(data.parent, (output, "users.parquet", "items.parquet"))
    prepared = manifest.get("recipe")
    if (data.name != output or not isinstance(prepared, dict) or prepared.get("mode") != mode
            or prepared.get("pair_rules") != MODEL_INPUT_VERSION or not isinstance(prepared.get("inputs"), dict)):
        raise ValueError(f"{data}: нужен проверенный комплект входов {model}/{mode}. "
                         f"Сначала запустите pipeline.{model}.")
    record = manifest["files"][output]
    recipe = {"version": TRAIN_VERSION, "model": model, "dataset": dataset.name, "mode": mode,
              "training": params, "data": {"sha256": record["sha256"]}, "inputs": prepared["inputs"],
              "min_rating": rating_threshold({}, prepared.get("min_rating")), "numpy": np.__version__}
    if model != "popularity":
        recipe.update(implicit=version("implicit"), scipy=version("scipy"))

    def build(work: Path, report: _Progress) -> None:
        started = perf_counter()
        arrays = stage.fit(data, params, report)
        metadata = recipe | {"training_seconds": perf_counter() - started}
        report(f"запись {MODEL_FILE}")
        np.savez(work / MODEL_FILE, metadata=json.dumps(metadata), **arrays)

    folder = materialize(model_folder(dataset.root / "trained", model, partition), dataset.name,
                         recipe, (MODEL_FILE,), build, {data: record["local"]}, publish=publish,
                         label=f"trained/{model}/{mode}", progress=progress)
    return folder / MODEL_FILE


if __name__ == "__main__":
    raise SystemExit(run_cli(__doc__, train, models=MODEL_STAGES, per_model=True, input_arg="input",
                             partition=True, progress=True))
