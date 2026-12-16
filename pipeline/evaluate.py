"""Оценка на полном каталоге. Персональные результаты остаются в памяти."""

from collections.abc import Iterable
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import polars as pl

from pipeline.metrics import ranking_metrics
from pipeline.ranking import ranking_options
from pipeline.tools.model_inputs import Fold
from pipeline.tools.progress import Progress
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
    source.check_fold(fold)
    data = fold.ranking
    report = Progress(f"{fold.dataset.name}/{source.model.NAME}/{fold.partition}", progress)
    started = perf_counter()
    model = source.model
    scores = ranking_metrics(model.rank, data, ks, report=report,
                             dense=model.DENSE_SCORES, workers=model.RANKING_THREADS)
    warm = np.diff(data.positive.indptr) > 0
    targets = np.diff(data.relevant.indptr)
    with report.step("Покрытие каталога и метрики по группам"):
        groups = scores.groups(warm, targets)
        users = scores.users(data.user_ids, warm, targets)
    report(f"Оценено {users.height:,} пользователей · каталог из {data.shape[1]:,} товаров")
    return EvaluationReport({
        **source.metadata, "k": ks, "metrics": groups["all"]["metrics"], "groups": groups,
        "ranking_seconds": perf_counter() - started, "users_evaluated": users.height,
        "items_in_catalog": data.shape[1], "positive_pairs_in_holdout": data.positive_pairs,
        "eligible_positive_pairs": data.relevant.nnz,
    }, users)


def print_results(results: dict[str, dict[str, EvaluationReport]]) -> None:
    for dataset, reports in results.items():
        for name, report in reports.items():
            data = report.data
            print(f"{dataset} / {name} · test · {data['users_evaluated']} пользователей")
            print(data["training"])
            print(data["metrics"])
