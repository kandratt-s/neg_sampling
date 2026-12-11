"""Оценка на полном каталоге. Метрики и персональные результаты остаются в памяти."""

from collections.abc import Iterable
from dataclasses import dataclass
from time import perf_counter

import polars as pl

from pipeline.ranking import ranking_metrics, ranking_options
from pipeline.split import protocol
from pipeline.tools.artifacts import _Progress
from pipeline.tools.model_inputs import Fold
from pipeline.train import TrainedModel


DEFAULT_KS = (3, 5, 10, 15, 20, 25, 30)


@dataclass(frozen=True)
class EvaluationReport:
    data: dict
    users: pl.DataFrame


def evaluate(
    source: TrainedModel, fold: Fold, *, ks: Iterable[int] = DEFAULT_KS, progress: bool = False,
) -> EvaluationReport:
    ks = ranking_options(ks)
    settings = protocol(fold.dataset) | {"partition": fold.partition}
    if any(source.metadata.get(k) != v for k, v in settings.items()):
        raise ValueError("Разбиение, фильтр или порог не соответствует обученной модели")
    data = fold.ranking
    if not source.model.matches_shape(*data.shape) or list(data.shape) != source.metadata["shape"]:
        raise ValueError("Размер обученной модели не совпадает с каталогом")
    report = _Progress(f"{fold.dataset.name}/{source.model.NAME}/{fold.partition}", progress)
    details = {}
    started = perf_counter()
    count, metrics = ranking_metrics(source.model.rank, data, ks, report=report, details=details)
    return EvaluationReport({
        **source.metadata, "k": ks, "metrics": metrics, "groups": details["groups"],
        "ranking_seconds": perf_counter() - started, "users_evaluated": count,
        "items_in_catalog": data.shape[1], "positive_pairs_in_holdout": data.positive_pairs,
        "eligible_positive_pairs": data.relevant.nnz,
    }, details["table"])
