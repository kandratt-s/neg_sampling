"""Подготовить данные, обучить модели и оценить сохранённые файлы."""

import sys
from collections.abc import Iterable
from pathlib import Path

if not __package__:  # python pipeline/main.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import download, evaluate, split, train, transform
from pipeline.tools.cli import run_cli
from pipeline.tools.configs import DatasetRef, load_dataset, split_boundaries
from pipeline.train import MODEL_STAGES


def run_pipeline(
    dataset: DatasetRef, models: Iterable[str] | None = None, *,
    validation_start: int | None = None, test_start: int | None = None, timestamp: int | None = None,
    min_rating: int | float | None = None, partition: split.Partition = "validation",
    ks: Iterable[int] = evaluate.DEFAULT_KS, negative_samples: int = evaluate.DEFAULT_NEGATIVE_SAMPLES,
    seed: int = evaluate.DEFAULT_SEED, progress: bool = False,
) -> dict[str, Path]:
    """Подготовить данные, обучить и оценить выбранные модели датасета.

    partition задаёт обучающие части и часть для оценки. Все модели получают одно разбиение.
    Возвращается словарь с именами моделей и путями к каталогам их обучающих входов.
    """
    split.training_mode(partition)
    ks = evaluate.ranking_options(ks, negative_samples, seed)
    selected = tuple(MODEL_STAGES) if models is None else tuple(dict.fromkeys(models))
    unknown = set(selected) - MODEL_STAGES.keys()
    if unknown:
        raise ValueError(f"Неизвестные модели: {', '.join(sorted(unknown))}")
    dataset = load_dataset(dataset)

    # Проверить границы до возможной загрузки больших исходников.
    validation_start, test_start = split_boundaries(
        dataset.options, validation_start=validation_start, test_start=test_start, timestamp=timestamp,
    )
    raw = download.download(dataset)
    events = transform.transform(raw, publish=True)
    holdout = split.split(
        events, validation_start=validation_start, test_start=test_start, publish=True,
    )

    model_inputs = {
        model: MODEL_STAGES[model].prepare(
            holdout, min_rating=min_rating, partition=partition, publish=True,
        )
        for model in selected
    }
    model_files = {
        model: train.train(
            prepared, dataset=dataset, model=model, partition=partition, publish=True, progress=progress,
        )
        for model, prepared in model_inputs.items()
    }
    for model, model_file in model_files.items():
        evaluate.evaluate(
            model_file, holdout, model=model, partition=partition, publish=True, progress=progress,
            ks=ks, negative_samples=negative_samples, seed=seed,
        )

    return {model: prepared.data.parent for model, prepared in model_inputs.items()}


def main() -> int:
    """Разобрать параметры общего запуска пайплайна и вернуть код завершения CLI."""
    return run_cli(__doc__, run_pipeline, models=MODEL_STAGES, cutoff=True, min_rating=True, partition=True,
                   ranking=True, progress=True)


if __name__ == "__main__":
    raise SystemExit(main())
