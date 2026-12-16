"""Подбор на validation, переобучение и сохранение итоговых весов."""

import json
from collections.abc import Callable, Iterable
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
    "als": {
        "alpha": (1.0, 5.0, 10.0, 20.0, 40.0, 100.0),
        "factors": (16, 32, 64),
        "regularization": (0.001, 0.01, 0.1, 1.0),
        "iterations": (10, 20, 30),
    },
    "item_knn": {"neighbors": (10, 40)},
}


@dataclass(frozen=True)
class TrainedModel:
    model: ModelInterface
    metadata: dict

    def check_fold(self, fold: Fold) -> None:
        """Проверить совместимость обученной модели с данными для оценки."""
        settings = fold.settings | {"partition": fold.partition}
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


@dataclass(frozen=True)
class _Search:
    base: dict
    stages: dict[str, list[dict]]


def _search(name: str, dataset: Dataset) -> _Search:
    """По умолчанию меняем по одному параметру. Явные варианты сравниваем за один этап."""
    base = training_params(name, dataset, {})
    if name not in dataset.tuning:
        stages = {
            key: [{key: value} for value in options if value != base[key]]
            for key, options in DEFAULT_TUNING.get(name, {}).items()
        }
        return _Search(base, stages)

    grid = dataset.tuning[name]
    if not isinstance(grid, (list, tuple)) or any(not isinstance(entry, dict) for entry in grid):
        raise ValueError(f"{dataset.name}: tuning[{name!r}] должен быть последовательностью словарей")
    variants = []
    for candidate in grid:
        params = training_params(name, dataset, candidate)
        changes = {key: value for key, value in params.items() if value != base[key]}
        if changes and changes not in variants:
            variants.append(changes)
    return _Search(base, {"варианты датасета": variants} if variants else {})


def tune(
    parts: Split, models: Iterable[str], *, progress: bool = False, record: Callable[[dict], None] | None = None,
) -> dict[str, dict]:
    """Подобрать параметры всех моделей на одном разбиении validation."""
    searches = {name: _search(name, parts.dataset) for name in models}
    if parts.validation.is_empty() or not any(plan.stages for plan in searches.values()):
        reason = "validation пуста" if parts.validation.is_empty() else "по одному варианту параметров"
        Progress(parts.dataset.name, progress)(f"Подбор пропущен · {reason}")
        return {name: plan.base for name, plan in searches.items()}
    validation = prepare_fold(parts, "validation", progress=progress)
    return {name: _best_params(name, plan, validation, progress, record) for name, plan in searches.items()}


def select_params(name: str, fold: Fold, *, progress: bool = False) -> dict:
    """Проверить базовую конфигурацию первой. При ничьей или пустой validation оставить первую."""
    if fold.partition != "validation":
        raise ValueError("Подбор параметров допускается только на validation")
    return _best_params(name, _search(name, fold.dataset), fold, progress)


def _best_params(
    name: str, plan: _Search, fold: Fold, progress: bool, record: Callable[[dict], None] | None = None,
) -> dict:
    report = Progress(f"{fold.dataset.name}/{name}/validation", progress)
    if not plan.stages or not fold.ranking.relevant.nnz:
        reason = "один вариант параметров" if not plan.stages else "нет доступных целей"
        report(f"Подбор пропущен · {reason}")
        return plan.base

    cls = MODELS[name]
    with report.step("Подготовка входных данных модели"):
        values = cls.prepare(fold)
    total = 1 + sum(map(len, plan.stages.values()))
    varying = sorted({key for stage in plan.stages.values() for changes in stage for key in changes})

    def describe(params: dict) -> str:
        return ", ".join(f"{key}={params[key]}" for key in varying)

    def ndcg_at_ten(params: dict, number: int) -> float:
        label = f"Вариант {number}/{total}"
        report(f"{label} · {describe(params)}")
        started = perf_counter()
        model = cls(**params).fit(values, report)
        trained = perf_counter()
        scores = ranking_metrics(model.rank, fold.ranking, (10,), report=report,
                                 dense=model.DENSE_SCORES, workers=model.RANKING_THREADS)
        score = float(scores.ndcg.mean())
        if record:
            record({
                **fold.settings, "partition": "validation", "model": name, "trial": number,
                "training": params, "training_seconds": trained - started, "ranking_seconds": perf_counter() - trained,
                "users_evaluated": len(fold.ranking.users), "items_in_catalog": fold.ranking.shape[1],
                "k": [10], "metrics": {"NDCG@10": score},
            })
        report(f"{label} · NDCG@10 = {score:.6f}")
        return score

    best = plan.base
    number = best_number = 1
    best_score = ndcg_at_ten(best, number)
    for step, (label, variants) in enumerate(plan.stages.items(), 1):
        report(f"Этап {step}/{len(plan.stages)} · {label}")
        start = best
        for changes in variants:
            number += 1
            params = start | changes
            score = ndcg_at_ten(params, number)
            if score > best_score:
                best, best_score, best_number = params, score, number
        report(f"Лучший вариант {best_number}/{total} · {describe(best)} · NDCG@10 = {best_score:.6f}")
    return best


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
        **fold.settings, "model": name, "partition": fold.partition,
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
