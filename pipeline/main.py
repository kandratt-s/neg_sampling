"""Подготовить данные для выбранных датасетов и моделей."""

import sys
from pathlib import Path

if not __package__:  # python pipeline/main.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import als, download, item_knn, popularity, split, transform
from pipeline.tools.cli import run_cli


MODEL_STAGES = {"als": als, "item_knn": item_knn, "popularity": popularity}


def run_pipeline(config_path, models=None, *, timestamp=None):
    selected = tuple(MODEL_STAGES) if models is None else tuple(dict.fromkeys(models))
    if unknown := set(selected) - MODEL_STAGES.keys():
        raise ValueError(f"Неизвестные модели: {', '.join(sorted(unknown))}")

    raw = download.prepare(config_path)
    events = transform.prepare(config_path, raw=raw)
    split_folder = split.prepare(config_path, events=events / "events.parquet", timestamp=timestamp)
    return {
        model: MODEL_STAGES[model].prepare(config_path, train=split_folder / "train.parquet")
        for model in selected
    }


def main():
    return run_cli(__doc__, run_pipeline, orchestrator=True, cutoff=True)


if __name__ == "__main__":
    raise SystemExit(main())
