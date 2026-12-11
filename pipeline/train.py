"""Подбор на validation, переобучение и сохранение итоговых весов."""

import json
from dataclasses import dataclass, fields
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from pipeline.datasets import Dataset
from pipeline.models import MODELS, ModelInterface
from pipeline.ranking import ranking_metrics
from pipeline.split import protocol
from pipeline.tools.artifacts import _Progress
from pipeline.tools.model_inputs import Fold


@dataclass(frozen=True)
class TrainedModel:
    model: ModelInterface
    metadata: dict

    def save(self, folder: Path) -> None:
        if self.metadata["partition"] != "test":
            raise ValueError("Можно сохранить только модель, обученную на train + validation")
        path = folder / f"{self.model.NAME}.npz"
        np.savez(path, metadata=json.dumps(self.metadata), **self.model.state_dict())


def training_params(model: str, dataset: Dataset, overrides: dict[str, Any]) -> dict[str, Any]:
    """Собрать и проверить параметры обучения выбранной модели.

    Настройки датасета переопределяют встроенные значения, overrides имеет приоритет.
    """
    if model not in MODELS:
        raise ValueError(f"Неизвестная модель {model!r}. Доступны: {', '.join(MODELS)}")
    defaults = {param.name: param.default for param in fields(MODELS[model]) if param.init}
    params = defaults | dataset.training.get(model, {}) | overrides
    unknown = params.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"{model}: неизвестные параметры обучения: {', '.join(sorted(unknown))}")
    for name, value in params.items():
        expected = type(defaults[name])
        if expected is float:
            valid = (type(value) in (float, int) and 0 <= value < float("inf")
                     and (value > 0 or name == "regularization"))
        elif expected is int:
            minimum = 0 if name in ("num_threads", "random_state") else 1
            valid = type(value) is int and minimum <= value <= np.iinfo(np.int32).max
        else:
            valid = type(value) is expected
        if not valid:
            raise ValueError(f"{model}: недопустимое значение {name}={value!r}")
    return params


def select_params(name: str, fold: Fold, *, progress: bool = False) -> dict:
    """Проверить базовую конфигурацию первой. При ничьей или пустой validation оставить первую."""
    if fold.partition != "validation":
        raise ValueError("Подбор параметров допускается только на validation")
    dataset = fold.dataset
    baseline = training_params(name, dataset, {})
    cls = MODELS[name]
    candidates = dataset.tuning.get(name, cls.TUNING)
    if not isinstance(candidates, (list, tuple)) or any(not isinstance(entry, dict) for entry in candidates):
        raise ValueError(f"{dataset.name}: tuning[{name!r}] должен быть последовательностью словарей")
    variants = [baseline]
    for candidate in candidates:
        params = training_params(name, dataset, candidate)
        if params not in variants:
            variants.append(params)

    report = _Progress(f"{dataset.name}/{name}/validation", progress)
    values = cls.prepare(fold)
    best, best_score = baseline, -1
    for params in variants:
        model = cls(**params).fit(values, report)
        _, metrics = ranking_metrics(model.rank, fold.ranking, (10,), report=report)
        score = metrics["NDCG@10"]
        report(f"{params} NDCG@10={score}")
        if score is not None and score > best_score:
            best, best_score = params, score
        del model
    return best


def train(name: str, fold: Fold, *, progress: bool = False, **overrides: Any) -> TrainedModel:
    """Обучить модель в памяти. Веса записывает только общий запуск после оценки."""
    params = training_params(name, fold.dataset, overrides)
    cls = MODELS[name]
    report = _Progress(f"{fold.dataset.name}/{name}/{fold.partition}", progress)
    values = cls.prepare(fold)
    started = perf_counter()
    model = cls(**params).fit(values, report)
    return TrainedModel(model, {
        **protocol(fold.dataset), "model": name, "partition": fold.partition,
        "training": params, "training_seconds": perf_counter() - started,
        "shape": list(fold.ranking.shape),
    })


def read_model(path: Path | str, dataset: Dataset) -> TrainedModel:
    """Загрузить финальную модель и проверить, что её можно применить к данному разбиению."""
    with np.load(path, allow_pickle=False) as saved:
        meta = json.loads(saved["metadata"].item())
        name = meta.get("model")
        if name not in MODELS:
            raise ValueError(f"Неизвестная модель {name!r}")
        if meta.get("partition") != "test" or any(meta.get(k) != v for k, v in protocol(dataset).items()):
            raise ValueError("Модель не соответствует итоговому разбиению")
        model = MODELS[name](**meta["training"])
        model.load_state_dict(saved)
        if not model.matches_shape(*meta["shape"]):
            raise ValueError("Размер сохранённой модели не соответствует каталогу")
    return TrainedModel(model, meta)
