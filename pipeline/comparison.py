"""Парные интервалы с общей выборкой пользователей для всех моделей и запусков."""

from dataclasses import dataclass

import numpy as np
import polars as pl

from pipeline.metrics import METRIC_NAMES


PROTOCOL = ("dataset", "partition", "validation_start", "test_start", "reviews_sha256",
            "core_n", "min_rating", "items_in_catalog", "users_evaluated")


@dataclass(frozen=True)
class _Group:
    scores: np.ndarray
    tops: list[tuple[np.ndarray, np.ndarray]]
    summary: dict

    def coverage(self, present: np.ndarray, size: int) -> float:
        """Посчитать объединение товаров отдельно для каждого запуска."""
        if not size:
            return 0.0
        counts = []
        for owners, items in self.tops:
            included = items[present[owners]]
            counts.append(np.count_nonzero(np.bincount(included)))
        return sum(counts) / (size * len(counts))


def _runs_by_seed(reports, k):
    runs = {}
    settings = None
    for report in reports:
        meta = report.data
        if k not in meta.get("k", ()) or not meta["users_evaluated"]:
            raise ValueError(f"Нужен непустой отчёт по пользователям с K={k}")
        training = dict(meta["training"])
        seed = training.pop("random_state", None)
        model = meta["model"]
        if model == "als":
            if type(seed) is not int:
                raise ValueError("В отчёте ALS отсутствует корректный random_state")
        elif model not in ("item_knn", "popularity") or seed is not None:
            raise ValueError("Неизвестная модель или недопустимый random_state")
        current = (model, training)
        if settings is not None and current != settings:
            raise ValueError("Разные модели или параметры внутри одной группы повторов")
        settings = current
        if seed in runs:
            raise ValueError(f"Для {model} нужен один отчёт" if seed is None else f"Повтор seed {seed}")
        table = report.users.sort("user_id")
        if table.height != meta["users_evaluated"] or table["user_id"].n_unique() != table.height:
            raise ValueError("Нарушена уникальность или численность пользователей")
        runs[seed] = meta, table
    return runs


def _encode_top(table: pl.DataFrame, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Связать каждую рекомендацию с её пользователем и уплотнить индексы товаров."""
    lists = table["top"].list.head(k)
    owners = np.repeat(np.arange(table.height), lists.list.len().to_numpy())
    ids = lists.explode().drop_nulls().to_numpy()
    _, codes = np.unique(ids, return_inverse=True)
    return owners, codes


def _group(runs, reference, k, names) -> _Group:
    first, users = reference
    keys = ["user_id", "warm", "targets"]
    values, tops, totals = [], [], []
    for state in sorted(runs):
        meta, table = runs[state]
        mismatch = [key for key in PROTOCOL if first.get(key) != meta.get(key)]
        if mismatch or not users.select(keys).equals(table.select(keys)):
            raise ValueError(f"Несопоставимые отчёты: {mismatch or 'пользователи или цели'}")
        values.append(table.select(names[:2]).to_numpy())
        totals.append([meta["metrics"][name] for name in names])
        tops.append(_encode_top(table, k))

    summary = {}
    for name, scores in zip(names, np.transpose(totals)):
        summary[name] = {"mean": float(np.mean(scores)),
                         "std": float(np.std(scores, ddof=1)) if len(scores) > 1 else None}
    return _Group(np.mean(values, axis=0), tops, summary)


def _bootstrap(left: _Group, right: _Group, size: int, samples: int, seed: int) -> np.ndarray:
    delta = right.scores - left.scores
    n = len(delta)
    rng = np.random.default_rng(seed)
    draws = np.empty((samples, 3))
    for draw in draws:
        rows = rng.integers(n, size=n)
        draw[:2] = delta[rows].mean(axis=0)
        present = np.bincount(rows, minlength=n) > 0
        draw[2] = right.coverage(present, size) - left.coverage(present, size)
    return np.quantile(draws, [0.025, 0.975], axis=0).T


def paired_interval(baseline, variant, *, k=10, samples=2000, seed=42):
    """Сравнить два списка EvaluationReport. Разность равна variant − baseline."""
    if type(k) is not int or k <= 0 or type(samples) is not int or samples < 1:
        raise ValueError("K и число выборок должны быть положительными целыми")
    left, right = _runs_by_seed(baseline, k), _runs_by_seed(variant, k)
    if not left or not right:
        raise ValueError("Обе группы отчётов должны быть непустыми")
    if None not in left and None not in right and left.keys() != right.keys():
        raise ValueError("Для двух вариантов ALS нужны одинаковые seed")

    names = [f"{metric}@{k}" for metric in METRIC_NAMES]
    reference = next(iter(left.values()))
    first, users = reference
    base = _group(left, reference, k, names)
    candidate = _group(right, reference, k, names)
    intervals = _bootstrap(base, candidate, first["items_in_catalog"], samples, seed)
    difference = {
        name: {"mean": candidate.summary[name]["mean"] - base.summary[name]["mean"], "ci95": ci.tolist()}
        for name, ci in zip(names, intervals)
    }
    return {
        "users": users.height, "seeds": sorted((left.keys() | right.keys()) - {None}),
        "bootstrap_seed": seed, "samples": samples,
        "baseline": base.summary, "variant": candidate.summary, "difference": difference,
    }
