"""Общие правила CLI для оркестратора и отдельных этапов."""

import argparse
import sys
from pathlib import Path

from .configs import CONFIGS, config_locks, load_dataset, parse_dataset, parse_model, read_toml
from .model_inputs import MODEL_MODES


def read_config(path):
    dataset = load_dataset(path)
    return dataset.root, dataset.options


def select_configs(paths, *, default_models=True, model=None):
    explicit = tuple(dict.fromkeys(path.resolve() for path in paths))
    dataset_defaults = sorted(path.resolve() for path in (CONFIGS / "datasets").glob("*.toml"))
    model_defaults = sorted(path.resolve() for path in (CONFIGS / "models").glob("*.toml"))
    datasets, models = [], []
    with config_locks([*explicit, *dataset_defaults, *model_defaults]):
        for path in explicit:
            config = read_toml(path)
            if "model" in config:
                models.append(parse_model(path, config))
            else:
                datasets.append(parse_dataset(path, config))
        if not datasets:
            datasets = [parse_dataset(path, read_toml(path)) for path in dataset_defaults]
        if not models and (default_models or model is not None):
            defaults = model_defaults if default_models else [CONFIGS / "models" / f"{model}.toml"]
            models = [parse_model(path, read_toml(path)) for path in defaults]
    if not datasets or (default_models and not models):
        raise ValueError("Не найдены конфиги датасетов или моделей")
    return datasets, models


def run_cli(description, run_dataset, *, model=None, orchestrator=False, cutoff=False, input_arg=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("configs", type=Path, nargs="*",
                        help="TOML датасетов и моделей. Для пропущенного вида действуют значения по умолчанию.")
    if cutoff:
        parser.add_argument("--validation-start", type=int, help="Начало validation в Unix-миллисекундах")
        parser.add_argument("--test-start", type=int, help="Начало test в Unix-миллисекундах")
        parser.add_argument("--timestamp", type=int, help="Совместимое имя для --test-start")
    if orchestrator or model is not None:
        parser.add_argument("--min-rating", type=float, help="Порог положительной оценки в обучающем корпусе")
        parser.add_argument("--mode", choices=MODEL_MODES, default="train",
                            help="train для подбора параметров, final для переобучения на train + validation")
    if input_arg is not None:
        parser.add_argument(f"--{input_arg}", type=Path, help="Локальный входной файл для одного датасета")
    args = parser.parse_intermixed_args()
    try:
        datasets, models = select_configs(args.configs, default_models=orchestrator, model=model)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    options = {}
    if cutoff:
        options.update(validation_start=args.validation_start, test_start=args.test_start, timestamp=args.timestamp)
    if orchestrator or model is not None:
        options.update(mode=args.mode, min_rating=args.min_rating)
    if orchestrator:
        options["models"] = models
    if input_arg is not None:
        local_input = getattr(args, input_arg)
        if local_input is not None and len(datasets) != 1:
            parser.error(f"--{input_arg} требует ровно один TOML датасета")
        options[input_arg] = local_input

    variants = [{}]
    if model is not None:
        variants = [{"model_config": config} for config in models if config.name == model]
        if not variants:
            print(f"{model}: пропуск по фильтру моделей", file=sys.stderr)
            return 0
    failed = False
    for dataset in datasets:
        for variant in variants:
            try:
                run_dataset(dataset, **options, **variant)
            except Exception as error:
                failed = True
                print(f"{dataset.name}: {error}", file=sys.stderr, flush=True)
    return int(failed)
