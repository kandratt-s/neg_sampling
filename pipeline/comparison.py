"""Парные интервалы с общей выборкой пользователей для всех моделей и запусков."""

import numpy as np


PROTOCOL = ("dataset", "partition", "validation_start", "test_start", "reviews_sha256",
            "core_n", "min_rating", "items_in_catalog", "users_evaluated")


def differences(a, b):
    return [key for key in PROTOCOL if a.get(key) != b.get(key)]


def _load(reports, k):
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


def paired_interval(baseline, variant, *, k=10, samples=2000, seed=42):
    """Сравнить два списка EvaluationReport. Разность равна variant − baseline."""
    if type(k) is not int or k <= 0 or type(samples) is not int or samples < 1:
        raise ValueError("K и число выборок должны быть положительными целыми")
    left, right = _load(baseline, k), _load(variant, k)
    if not left or not right:
        raise ValueError("Обе группы отчётов должны быть непустыми")
    if None not in left and None not in right and left.keys() != right.keys():
        raise ValueError("Для двух вариантов ALS нужны одинаковые seed")
    seeds = sorted((left.keys() | right.keys()) - {None})
    first, users = next(iter(left.values()))
    by_user = ["user_id", "warm", "targets"]
    names = [f"Recall@{k}", f"NDCG@{k}", f"Coverage@{k}"]
    n, size = users.height, first["items_in_catalog"]
    scores, coverage, summary = [], [], {}
    for label, runs in (("baseline", left), ("variant", right)):
        values, tops, totals = [], [], []
        # Детерминированный результат участвует один раз, даже при нескольких запусках ALS.
        for state in sorted(runs):
            meta, table = runs[state]
            mismatch = differences(first, meta)
            if mismatch or not users.select(by_user).equals(table.select(by_user)):
                raise ValueError(f"Несопоставимые отчёты: {mismatch or 'пользователи или цели'}")
            values.append(table.select(names[:2]).to_numpy())
            totals.append([meta["metrics"][name] for name in names])
            # Сжать идентификаторы до числа разных рекомендаций и запомнить владельцев.
            lists = table["top"].list.head(k)
            owners = np.repeat(np.arange(n), lists.list.len().to_numpy())
            ids = lists.explode().drop_nulls().to_numpy()
            _, codes = np.unique(ids, return_inverse=True)
            tops.append((owners, codes))
        scores.append(np.mean(values, axis=0))
        coverage.append(tops)
        summary[label] = {name: {"mean": float(np.mean(v)),
                                 "std": float(np.std(v, ddof=1)) if len(v) > 1 else None}
                          for name, v in zip(names, np.transpose(totals))}

    def mean_coverage(tops, present):
        if not size:
            return 0.0
        counts = (np.count_nonzero(np.bincount(codes[present[owners]])) for owners, codes in tops)
        return sum(counts) / (size * len(tops))

    delta = scores[1] - scores[0]
    rng = np.random.default_rng(seed)
    draws = np.empty((samples, 3))
    for i in range(samples):
        rows = rng.integers(n, size=n)
        draws[i, :2] = delta[rows].mean(axis=0)
        present = np.bincount(rows, minlength=n) > 0
        draws[i, 2] = mean_coverage(coverage[1], present) - mean_coverage(coverage[0], present)
    summary["difference"] = {
        name: {"mean": summary["variant"][name]["mean"] - summary["baseline"][name]["mean"],
               "ci95": np.quantile(values, [0.025, 0.975]).tolist()}
        for name, values in zip(names, draws.T)}
    return {"users": n, "seeds": seeds, "bootstrap_seed": seed, "samples": samples, **summary}
