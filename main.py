"""Полный цикл от исходных отзывов до итоговой оценки и сохранения моделей."""

import sys
from collections.abc import Iterable

from pipeline import download, evaluate, split, train, transform
from pipeline.datasets import BeautyDataset, BooksDataset, Dataset, ToysDataset
from pipeline.models import MODELS as MODEL_CLASSES
from pipeline.ranking import ranking_options
from pipeline.tools.artifacts import outputs
from pipeline.tools.model_inputs import prepare_fold


DATASETS = (BeautyDataset(), BooksDataset(), ToysDataset())
MODELS = tuple(MODEL_CLASSES)
KS = evaluate.DEFAULT_KS


def run_pipeline(
    datasets: Iterable[Dataset] | Dataset, models: Iterable[str] = MODELS, *,
    ks: Iterable[int] = KS, progress: bool = False,
) -> dict[str, dict[str, evaluate.EvaluationReport]]:
    """Подобрать параметры на validation и оценить переобученные модели на test."""
    datasets = (datasets,) if isinstance(datasets, Dataset) else tuple(datasets)
    selected = tuple(dict.fromkeys(models))
    if not selected or set(selected) - MODEL_CLASSES.keys():
        raise ValueError(f"Выберите модели из {tuple(MODEL_CLASSES)}")
    if len({d.name for d in datasets}) != len(datasets):
        raise ValueError("Имена датасетов не должны повторяться")
    ks = ranking_options(ks)
    for dataset in datasets:
        split.protocol(dataset)  # Проверить границы и порог до загрузки исходников.

    results = {}
    with outputs(datasets) as folders:
        for dataset in datasets:
            folder = folders[dataset.folder]
            if progress:
                print(f"{dataset.name} · подготовка отзывов и разбиение", flush=True)
            reviews = download.download(dataset)
            parts = split.split(transform.transform(reviews), dataset, folder)

            if progress:
                print(f"{dataset.name} · подбор параметров по NDCG@10", flush=True)
            validation = prepare_fold(parts, "validation")
            params = {name: train.select_params(name, validation, progress=progress) for name in selected}
            del validation

            if progress:
                print(f"{dataset.name} · обучение на train + validation и оценка на test", flush=True)
            test = prepare_fold(parts, "test")
            del parts
            reports = {}
            for name in selected:
                fitted = train.train(name, test, progress=progress, **params[name])
                reports[name] = evaluate.evaluate(fitted, test, ks=ks, progress=progress)
                fitted.save(folder)
                del fitted
            results[dataset.name] = reports
            del test
    return results


def main() -> None:
    results = run_pipeline(DATASETS, MODELS, ks=KS, progress=True)
    for dataset, reports in results.items():
        for name, report in reports.items():
            data = report.data
            print(f"{dataset} / {name} · test · {data['users_evaluated']} пользователей")
            print(data["training"])
            print(data["metrics"])


if __name__ == "__main__":
    if len(sys.argv) > 1:
        raise SystemExit("Настройки запуска задаются в main.py. Запустите файл без аргументов.")
    main()
