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
    """Запустить этапы и вернуть каталоги входов моделей по имени модели."""
    split.training_mode(partition)
    ks = evaluate.ranking_options(ks, negative_samples, seed)
    selected = tuple(MODEL_STAGES) if models is None else tuple(dict.fromkeys(models))
    unknown = set(selected) - MODEL_STAGES.keys()
    if unknown:
        raise ValueError(f"Неизвестные модели: {', '.join(sorted(unknown))}")
    dataset = load_dataset(dataset)

    # Проверить границы до возможной загрузки больших исходников.
    validation_start, test_start = split_boundaries(dataset.options, validation_start=validation_start,
                                                    test_start=test_start, timestamp=timestamp)
    events = transform.transform(download.download(dataset), publish=True)
    holdout = split.split(events, validation_start=validation_start, test_start=test_start, publish=True)
    prepared = {name: MODEL_STAGES[name].prepare(
        holdout, min_rating=min_rating, publish=True, partition=partition) for name in selected}
    saved = {name: train.train(model_input, dataset=dataset, model=name, partition=partition,
                               publish=True, progress=progress) for name, model_input in prepared.items()}
    for name, model_file in saved.items():
        evaluate.evaluate(model_file, holdout, model=name, partition=partition, publish=True,
                          ks=ks, negative_samples=negative_samples, seed=seed, progress=progress)
    return {name: model_input.data.parent for name, model_input in prepared.items()}


def main() -> int:
    return run_cli(__doc__, run_pipeline, models=MODEL_STAGES, cutoff=True, min_rating=True, partition=True,
                   ranking=True, progress=True)


if __name__ == "__main__":
    raise SystemExit(main())
