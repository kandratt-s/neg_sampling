"""Подготовить данные для выбранных датасетов и моделей."""

import sys
from collections import Counter
from pathlib import Path

if not __package__:  # python pipeline/main.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import als, download, item_knn, popularity, split, transform
from pipeline.tools.cli import run_cli
from pipeline.tools.configs import (
    DatasetConfig, ModelConfig, config_locks, dataset_path, load_dataset, load_model, model_path,
    split_boundaries,
)


MODEL_STAGES = {"als": als, "item_knn": item_knn, "popularity": popularity}


def run_pipeline(dataset, models=None, *, validation_start=None, test_start=None, timestamp=None,
                 min_rating=None):
    selected = tuple(MODEL_STAGES) if models is None else tuple(models)
    entries = {}
    for model in selected:
        path = model.path if isinstance(model, ModelConfig) else model_path(model)
        entries.setdefault(path, model)
    unread = [path for path, model in entries.items() if not isinstance(model, ModelConfig)]
    if not isinstance(dataset, DatasetConfig):
        unread.append(dataset_path(dataset))
    with config_locks(unread):
        dataset = load_dataset(dataset)
        configs = [load_model(model) for model in entries.values()]

    # Проверить границы до возможной загрузки больших исходников.
    validation_start, test_start = split_boundaries(dataset.options, validation_start=validation_start,
                                                    test_start=test_start, timestamp=timestamp)
    events = transform.transform(download.download(dataset), publish=True)
    holdout = split.split(events, validation_start=validation_start, test_start=test_start, publish=True)
    names = Counter(config.name for config in configs)
    folders = {name: MODEL_STAGES[name].prepare(holdout, min_rating=min_rating, publish=True).data.parent
               for name in names}
    return {config.name if names[config.name] == 1 else str(config.path): folders[config.name]
            for config in configs}


def main():
    return run_cli(__doc__, run_pipeline, orchestrator=True, cutoff=True)


if __name__ == "__main__":
    raise SystemExit(main())
