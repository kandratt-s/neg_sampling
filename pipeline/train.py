"""Подбор на validation, переобучение и сохранение итоговых весов."""

import json
from collections.abc import Iterable
from dataclasses import dataclass, fields
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from pipeline.datasets import Dataset
from pipeline.metrics import ranking_metrics
from pipeline.models import MODELS, ModelInterface
from pipeline.split import Split, protocol
from pipeline.tools.model_inputs import Fold, prepare_fold
from pipeline.tools.progress import Progress


DEFAULT_TUNING = {
    "als": ({"factors": 32}, {"regularization": 0.1}),
    "item_knn": ({"neighbors": 10}, {"neighbors": 40}),
}


@dataclass(frozen=True)
class TrainedModel:
    model: ModelInterface
    metadata: dict

    def check_fold(self, fold: Fold) -> None:
        """Проверить совместимость обученной модели с данными для оценки."""
        settings = protocol(fold.dataset) | {"partition": fold.partition}
        if any(self.metadata.get(k) != v for k, v in settings.items()):
            raise ValueError("Разбиение, фильтр или порог не соответствует обученной модели")
        shape = fold.ranking.shape
        if not self.model.matches_shape(*shape) or list(shape) != self.metadata["shape"]:
            raise ValueError("Размер обученной модели не совпадает с каталогом")

    def save(self, folder: Path, *, progress: bool = False) -> None:
        if self.metadata["partition"] != "test":
            raise ValueError("Можно сохранить только модель, обученную на train + validation")
        path = folder / f"{self.model.NAME}.npz"
        with Progress(self.metadata["dataset"], progress).step(f"Запись {path.name}"):
            np.savez(path, metadata=json.dumps(self.metadata), **self.model.state_dict())


def _valid_param(name: str, value: Any, default: Any) -> bool:
    if type(default) is int:
        minimum = 0 if name in ("num_threads", "random_state") else 1
        return type(value) is int and minimum <= value <= np.iinfo(np.int32).max
    if type(default) is float:
        if type(value) not in (int, float) or not 0 <= value < float("inf"):
            return False
        return value > 0 or name == "regularization"
    return type(value) is type(default)


def training_params(model: str, dataset: Dataset, overrides: dict[str, Any]) -> dict[str, Any]:
    """Применить к параметрам модели настройки датасета и явные переопределения."""
    if model not in MODELS:
        raise ValueError(f"Неизвестная модель {model!r}. Доступны: {', '.join(MODELS)}")
    defaults = {field.name: field.default for field in fields(MODELS[model]) if field.init}
    params = defaults | dataset.training.get(model, {}) | overrides
    unknown = params.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"{model}: неизвестные параметры обучения: {', '.join(sorted(unknown))}")
    for name, value in params.items():
        if not _valid_param(name, value, defaults[name]):
            raise ValueError(f"{model}: недопустимое значение {name}={value!r}")
    return params


def _candidates(name: str, dataset: Dataset) -> list[dict]:
    """Начать с базовой конфигурации и убрать повторяющиеся варианты."""
    variants = [training_params(name, dataset, {})]
    grid = dataset.tuning.get(name, DEFAULT_TUNING.get(name, ()))
    if not isinstance(grid, (list, tuple)) or any(not isinstance(entry, dict) for entry in grid):
        raise ValueError(f"{dataset.name}: tuning[{name!r}] должен быть последовательностью словарей")
    for candidate in grid:
        params = training_params(name, dataset, candidate)
        if params not in variants:
            variants.append(params)
    return variants


def tune(parts: Split, models: Iterable[str], *, progress: bool = False) -> dict[str, dict]:
    """Подобрать параметры всех моделей на одном разбиении validation."""
    grids = {name: _candidates(name, parts.dataset) for name in models}
    if parts.validation.is_empty() or all(len(grid) == 1 for grid in grids.values()):
        reason = "validation пуста" if parts.validation.is_empty() else "по одному варианту параметров"
        Progress(parts.dataset.name, progress)(f"Подбор пропущен · {reason}")
        return {name: grid[0] for name, grid in grids.items()}
    validation = prepare_fold(parts, "validation", progress=progress)
    return {name: _best_params(name, grid, validation, progress) for name, grid in grids.items()}


def select_params(name: str, fold: Fold, *, progress: bool = False) -> dict:
    """Проверить базовую конфигурацию первой. При ничьей или пустой validation оставить первую."""
    if fold.partition != "validation":
        raise ValueError("Подбор параметров допускается только на validation")
    return _best_params(name, _candidates(name, fold.dataset), fold, progress)


def _best_params(name: str, variants: list[dict], fold: Fold, progress: bool) -> dict:
    report = Progress(f"{fold.dataset.name}/{name}/validation", progress)
    if len(variants) == 1 or not fold.ranking.relevant.nnz:
        reason = "один вариант параметров" if len(variants) == 1 else "нет доступных целей"
        report(f"Подбор пропущен · {reason}")
        return variants[0]

    cls = MODELS[name]
    with report.step("Подготовка входных данных модели"):
        values = cls.prepare(fold)
    varying = [key for key in variants[0] if any(v[key] != variants[0][key] for v in variants)]

    def ndcg_at_ten(i: int) -> float:
        params = variants[i]
        label = f"Вариант {i + 1}/{len(variants)}"
        report(f"{label} · " + ", ".join(f"{key}={params[key]}" for key in varying))
        model = cls(**params).fit(values, report)
        scores = ranking_metrics(model.rank, fold.ranking, (10,), report=report, dense=model.DENSE_SCORES)
        score = float(scores.ndcg.mean())
        report(f"{label} · NDCG@10 = {score:.6f}")
        return score

    best = max(range(len(variants)), key=ndcg_at_ten)
    report(f"Выбран вариант {best + 1}/{len(variants)}")
    return variants[best]


def train(name: str, fold: Fold, *, progress: bool = False, **overrides: Any) -> TrainedModel:
    """Обучить модель в памяти. Веса записывает только общий запуск после оценки."""
    params = training_params(name, fold.dataset, overrides)
    cls = MODELS[name]
    report = Progress(f"{fold.dataset.name}/{name}/{fold.partition}", progress)
    with report.step("Подготовка входных данных модели"):
        values = cls.prepare(fold)
    history = "train + validation" if fold.partition == "test" else "train"
    report(f"Обучение на {history}")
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
