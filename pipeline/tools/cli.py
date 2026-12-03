"""Чтение TOML и общие правила запуска этапов."""

import argparse
import sys
import tomllib
from pathlib import Path


CONFIGS = Path(__file__).resolve().parents[2] / "configs"
MODELS = ("als", "item_knn", "popularity")


def read_toml(path):
    with path.open("rb") as stream:
        return tomllib.load(stream)


def read_config(path):
    config = read_toml(path)
    return (path.parent / config["root"]).resolve(), config


def model_name(path, config):
    name = config.get("model")
    if name not in MODELS:
        raise ValueError(f"{path}: model должен быть одним из {', '.join(MODELS)}")
    return name


def select_configs(paths, *, default_models=True):
    datasets, models = [], []
    for path in dict.fromkeys(path.resolve() for path in paths):
        config = read_toml(path)
        if "model" in config:
            models.append(model_name(path, config))
        elif "reviews" in config:
            datasets.append(path)
        else:
            raise ValueError(f"{path}: ожидается конфиг датасета или модели")

    if not datasets:
        datasets = sorted((CONFIGS / "datasets").glob("*.toml"))
    if not models and default_models:
        models = [model_name(path, read_toml(path))
                  for path in sorted((CONFIGS / "models").glob("*.toml"))]
    if not datasets or (default_models and not models):
        raise ValueError("Не найдены конфиги датасетов или моделей")
    return datasets, tuple(dict.fromkeys(models))


def run_cli(description, run_dataset, *, model=None, orchestrator=False, cutoff=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("configs", type=Path, nargs="*",
                        help="TOML датасетов и моделей. Для пропущенного вида действуют значения по умолчанию.")
    if cutoff:
        parser.add_argument("--timestamp", type=int, help="Граница train/test в Unix-миллисекундах")
    args = parser.parse_intermixed_args()
    try:
        datasets, models = select_configs(args.configs, default_models=orchestrator)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    if model is not None and models and model not in models:
        print(f"{model}: пропуск по фильтру моделей", file=sys.stderr)
        return 0
    options = {}
    if cutoff:
        options["timestamp"] = args.timestamp
    if orchestrator:
        options["models"] = models
    failed = False
    for path in datasets:
        try:
            run_dataset(path, **options)
        except Exception as error:
            failed = True
            print(f"{path.stem}: {error}", file=sys.stderr, flush=True)
    return int(failed)
