"""Полный цикл от исходных отзывов до итоговой оценки и сохранения моделей."""

import sys
from collections.abc import Iterable
from pathlib import Path

from pipeline.datasets import BeautyDataset, BooksDataset, Dataset, ToysDataset, select_datasets
from pipeline.download import download
from pipeline.evaluate import DEFAULT_KS, EvaluationReport, evaluate, print_results
from pipeline.models import MODELS as MODEL_CLASSES, select_models
from pipeline.ranking import ranking_options
from pipeline.split import split
from pipeline.tools.artifacts import outputs
from pipeline.tools.model_inputs import prepare_fold
from pipeline.train import train, tune
from pipeline.transform import transform


DATASETS = (BeautyDataset(), BooksDataset(), ToysDataset())
MODELS = tuple(MODEL_CLASSES)
KS = DEFAULT_KS


def run_dataset(
    dataset: Dataset, folder: Path, models: tuple[str, ...], ks: list[int], progress: bool,
) -> dict[str, EvaluationReport]:
    """Пройти этапы одного датасета, обрабатывая модели по очереди."""
    reviews = download(dataset, progress=progress)
    parts = split(transform(reviews, progress=progress), dataset, folder, progress=progress)
    params = tune(parts, models, progress=progress)
    test = prepare_fold(parts, "test", progress=progress)
    del parts  # Освободить таблицы событий до обучения финальных моделей.

    reports = {}
    for name in models:
        fitted = train(name, test, progress=progress, **params[name])
        reports[name] = evaluate(fitted, test, ks=ks, progress=progress)
        fitted.save(folder, progress=progress)
        del fitted
    return reports


def run_pipeline(
    datasets: Iterable[Dataset] | Dataset, models: Iterable[str] = MODELS, *,
    ks: Iterable[int] = KS, progress: bool = False,
) -> dict[str, dict[str, EvaluationReport]]:
    """Проверить настройки и опубликовать результаты всех датасетов вместе."""
    datasets = select_datasets(datasets)
    models = select_models(models)
    ks = ranking_options(ks)
    with outputs(datasets, progress=progress) as folders:
        return {
            dataset.name: run_dataset(dataset, folders[dataset.folder], models, ks, progress)
            for dataset in datasets
        }


def main() -> None:
    print_results(run_pipeline(DATASETS, MODELS, ks=KS, progress=True))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        raise SystemExit("Настройки запуска задаются в main.py. Запустите файл без аргументов.")
    main()
