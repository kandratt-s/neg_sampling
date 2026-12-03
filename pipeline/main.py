"""Подготовить данные для выбранных датасетов и моделей."""

import sys
from collections import Counter
from pathlib import Path

if not __package__:  # python pipeline/main.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import als, api, item_knn, popularity
from pipeline.tools.cli import run_cli
from pipeline.tools.configs import (
    DatasetConfig, ModelConfig, config_locks, dataset_path, load_dataset, load_model, model_path,
    split_boundaries,
)
from pipeline.tools.model_inputs import check_mode


MODEL_STAGES = {"als": als, "item_knn": item_knn, "popularity": popularity}


def run_pipeline(config_path, models=None, *, validation_start=None, test_start=None, timestamp=None,
                 mode="train", min_rating=None):
    check_mode(mode)
    selected = tuple(MODEL_STAGES) if models is None else tuple(models)
    paths = [model.path if isinstance(model, ModelConfig) else model_path(model) for model in selected]
    dataset_file = config_path.path if isinstance(config_path, DatasetConfig) else dataset_path(config_path)
    with config_locks([dataset_file, *paths]):
        dataset = load_dataset(config_path)
        configs = {}
        for entry, path in zip(selected, paths):
            if path not in configs:
                configs[path] = load_model(entry)
    validation_start, test_start = split_boundaries(dataset.options, validation_start=validation_start,
                                                    test_start=test_start, timestamp=timestamp)
    names = Counter(config.name for config in configs.values())
    events = api.transform(api.download(dataset), publish=True)
    holdout = api.split(events, validation_start=validation_start, test_start=test_start, publish=True)
    folders = {}
    for config in configs.values():
        stage = getattr(api, config.name)
        prepared = stage(holdout, mode=mode, min_rating=min_rating, model_config=config, publish=True)
        key = config.name if names[config.name] == 1 else str(config.path)
        folders[key] = prepared.data.parent
    return folders


def main():
    return run_cli(__doc__, run_pipeline, orchestrator=True, cutoff=True)


if __name__ == "__main__":
    raise SystemExit(main())
