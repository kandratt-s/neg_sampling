"""Общие правила CLI для оркестратора и отдельных этапов."""

import argparse
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from .configs import CONFIGS, DatasetConfig, load_dataset


def select_datasets(paths: Iterable[Path]) -> list[DatasetConfig]:
    """Прочитать указанные TOML датасетов или все файлы штатного каталога."""
    selected = tuple(dict.fromkeys(path.resolve() for path in paths))
    if not selected:
        selected = tuple(sorted(path.resolve() for path in (CONFIGS / "datasets").glob("*.toml")))
    if not selected:
        raise ValueError("Не найдены конфиги датасетов")
    return [load_dataset(path) for path in selected]


def run_cli(
    description: str | None, run_dataset: Callable[..., object], *, models: Iterable[str] = (),
    per_model: bool = False, cutoff: bool = False, min_rating: bool = False, input_arg: str | None = None,
    partition: bool = False, ranking: bool = False, progress: bool | None = None,
    bind_dataset: Callable[[DatasetConfig], dict[str, Any]] | None = None,
) -> int:
    """Разобрать параметры CLI, выполнить этап и вернуть код завершения.

    bind_dataset готовит общий вход для всех выбранных моделей датасета.
    """
    available_models = tuple(models)
    parser = argparse.ArgumentParser(
        description=description, argument_default=argparse.SUPPRESS, allow_abbrev=False,
    )
    parser.add_argument("configs", type=Path, nargs="*", default=[],
                        help="TOML датасетов. Без аргументов используются все настроенные датасеты.")
    if available_models:
        parser.add_argument("--model", action="append", choices=available_models,
                            help="Модель для запуска. Флаг можно повторить. По умолчанию запускаются все.")
    if cutoff:
        parser.add_argument("--validation-start", type=int, help="Начало validation в Unix-миллисекундах")
        parser.add_argument("--test-start", type=int, help="Начало test в Unix-миллисекундах")
        parser.add_argument("--timestamp", type=int, help="Совместимое имя для --test-start")
    if min_rating:
        parser.add_argument("--min-rating", type=float, help="Порог положительной оценки в обучающем корпусе")
    if input_arg is not None:
        parser.add_argument(f"--{input_arg}", dest="source", type=Path,
                            help="Локальный входной файл для одного датасета")
    if partition:
        parser.add_argument("--partition", choices=("validation", "test"),
                            help="Оцениваемая часть разбиения (по умолчанию validation)")
    if ranking:
        parser.add_argument("--k", dest="ks", type=int, action="append", help="K для Recall@K, NDCG@K и Coverage@K")
        parser.add_argument("--negative-samples", type=int, help="Сколько фоновых кандидатов брать на пользователя")
        parser.add_argument("--seed", type=int, help="Начальное состояние генератора кандидатов")

    options = vars(parser.parse_intermixed_args())
    try:
        datasets = select_datasets(options.pop("configs"))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    selected = tuple(dict.fromkeys(options.pop("model", available_models)))
    if "source" in options:
        if len(datasets) != 1:
            parser.error(f"--{input_arg} требует ровно один TOML датасета")
        if available_models and len(selected) != 1:
            parser.error(f"--{input_arg} требует одну модель через --model")

    if per_model:
        runs = [{"model": name} for name in selected]
    else:
        runs = [{"models": selected}] if available_models else [{}]
    if input_arg is not None:
        options["publish"] = True
    if progress is not None:
        options["progress"] = progress
    status = 0
    for dataset in datasets:
        try:
            dataset_args = {"dataset": dataset} if bind_dataset is None else bind_dataset(dataset)
            for selection in runs:
                run_dataset(**dataset_args, **options, **selection)
        except Exception as error:
            status = 1
            print(f"{dataset.name}: {error}", file=sys.stderr, flush=True)
    return status
