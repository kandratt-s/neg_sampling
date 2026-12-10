"""Загрузить сохранённые модели и посчитать Recall@K, NDCG@K и Coverage@K."""

import json
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if not __package__:  # python pipeline/evaluate.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from pipeline.split import Partition, Split, published_split, training_inputs, training_mode
from pipeline.tools.artifacts import _Progress, checked_manifest, input_version, latest, materialize
from pipeline.tools.cli import run_cli, select_datasets
from pipeline.tools.configs import DatasetRef, dataset_for, load_dataset, rating_threshold
from pipeline.tools.files import read_json, write_json
from pipeline.tools.model_inputs import ItemIndices, Scorer, axis
from pipeline.train import MODEL_FILE, MODEL_STAGES, TRAIN_VERSION


if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


METRICS_FILE = "metrics.json"
EVALUATION_VERSION = 2
METRIC_NAMES = ("Recall", "NDCG", "Coverage")
DEFAULT_KS = (3, 5, 10, 15, 20, 25, 30)
DEFAULT_NEGATIVE_SAMPLES = 100
DEFAULT_SEED = 42


def evaluation_data(
    train_paths: list[Path], holdout_path: Path, threshold: int | float,
) -> tuple[tuple[int, int], pl.DataFrame, pl.DataFrame, int]:
    """Вернуть размеры (пользователи, товары), историю, релевантные пары и число положительных пар."""
    train = pl.scan_parquet(train_paths)
    users = axis(train, "user").collect(engine="streaming")
    items = axis(train, "item").collect(engine="streaming")
    shape = (users.height, items.height)
    positives = (
        pl.scan_parquet(holdout_path).filter(pl.col("rating") >= threshold)
        .select("user_id", "item_id").unique().collect(engine="streaming")
    )
    known = (positives.join(users, on="user_id").join(items, on="item_id")
             .select("user_id", "user_idx", "item_idx"))
    history = (
        train.join(known.select("user_id", "user_idx").unique().lazy(), on="user_id")
        .join(items.lazy(), on="item_id")
        .group_by("user_idx", "item_idx").agg((pl.col("rating").max() >= threshold).alias("positive"))
        .sort("user_idx", "item_idx").collect(engine="streaming")
    )
    warm_users = history.filter("positive").select("user_idx").unique()
    relevant = (
        known.select("user_idx", "item_idx").join(warm_users, on="user_idx", how="semi")
        .join(history.select("user_idx", "item_idx"), on=("user_idx", "item_idx"), how="anti")
        .sort("user_idx", "item_idx")
    )
    return shape, history, relevant, positives.height


def sample_candidates(
    rng: np.random.Generator, n_items: int, seen: ItemIndices, relevant: ItemIndices, size: int,
) -> ItemIndices:
    """Вернуть отсортированные релевантные и фоновые кандидаты без просмотров из обучающей истории."""
    excluded = np.union1d(seen, relevant)
    available = n_items - excluded.size
    positions = rng.choice(available, size=min(size, available), replace=False)
    # Перевести позиции в дополнении к excluded в индексы полного каталога.
    other = positions + np.searchsorted(excluded - np.arange(excluded.size), positions, side="right")
    return np.sort(np.concatenate((relevant, other)))


def ranking_metrics(
    score: Scorer, shape: tuple[int, int], history: pl.DataFrame, relevant: pl.DataFrame,
    ks: Sequence[int], negative_samples: int, seed: int, *, report: _Progress,
) -> tuple[int, dict[str, float | None]]:
    """Ранжировать кандидатов и вернуть число пользователей и метрики для каждого K."""
    rng = np.random.default_rng(seed)
    users, starts = np.unique(relevant["user_idx"].to_numpy(), return_index=True)
    count = int(users.size)
    if not count:
        report("ранжирование — 0/0 пользователей")
        return 0, {f"{name}@{k}": None for name in METRIC_NAMES for k in ks}

    offsets = np.append(starts, relevant.height)
    history_users = history["user_idx"].to_numpy()
    left = np.searchsorted(history_users, users, side="left")
    right = np.searchsorted(history_users, users, side="right")
    seen_items = history["item_idx"].to_numpy()
    positive_history = history["positive"].to_numpy()
    relevant_items = relevant["item_idx"].to_numpy()

    cutoffs = np.asarray(ks, dtype=np.int64)
    catalog_size = shape[1]
    max_rank = min(max(ks), catalog_size)
    ranks = np.arange(1, max_rank + 1)
    discounts = 1.0 / np.log2(ranks + 1)
    best_rank = np.full(catalog_size, max_rank + 1)
    ideal = np.concatenate(([0.0], np.cumsum(discounts)))
    recall, ndcg = np.zeros(len(ks)), np.zeros(len(ks))

    for row, user in enumerate(tqdm(users, desc=f"{report.label}: ранжирование", unit="польз.",
                                    disable=not report.enabled)):
        truth = relevant_items[offsets[row]:offsets[row + 1]]
        window = slice(left[row], right[row])
        seen = seen_items[window]
        candidates = sample_candidates(rng, catalog_size, seen, truth, negative_samples)
        scores = score(user, seen[positive_history[window]], candidates).astype(np.float64, copy=False)
        if not np.isfinite(scores).all():
            raise ValueError("Модель вернула NaN или бесконечные оценки")
        top = candidates[np.lexsort((candidates, -scores))[:max_rank]]
        best_rank[top] = np.minimum(best_rank[top], ranks[:top.size])
        hits = np.isin(top, truth)
        at = np.minimum(cutoffs, hits.size) - 1
        recall += hits.cumsum()[at] / truth.size
        ndcg += (hits * discounts[:hits.size]).cumsum()[at] / ideal[np.minimum(cutoffs, truth.size)]

    metrics = {}
    for name, totals in (("Recall", recall), ("NDCG", ndcg)):
        metrics.update({f"{name}@{k}": float(total / count) for k, total in zip(ks, totals)})
    for k in ks:
        covered = np.count_nonzero(best_rank <= min(k, max_rank))
        metrics[f"Coverage@{k}"] = covered / catalog_size
    return count, metrics


def ranking_options(ks: Iterable[int], negative_samples: int, seed: int) -> list[int]:
    ks = tuple(ks)
    if not ks or any(type(k) is not int or not 1 <= k <= np.iinfo(np.int64).max for k in ks):
        raise ValueError("Укажите положительные целые K")
    if type(negative_samples) is not int or negative_samples <= 0 or type(seed) is not int or seed < 0:
        raise ValueError("negative_samples должен быть положительным целым, seed — неотрицательным целым")
    return sorted(set(ks))


def evaluate(
    source: Path | str | None = None, holdout: Split | None = None, *, dataset: DatasetRef | None = None,
    model: str | None = None, partition: Partition = "validation", ks: Iterable[int] = DEFAULT_KS,
    negative_samples: int = DEFAULT_NEGATIVE_SAMPLES, seed: int = DEFAULT_SEED,
    publish: bool = False, progress: bool = False,
) -> Path:
    """Оценить NPZ на validation или test и вернуть путь к JSON с метриками.

    При source=None модель выбирается по имени. При holdout=None используется опубликованное разбиение.
    """
    dataset = dataset_for(dataset, holdout.dataset if holdout else None)
    if model is not None and model not in MODEL_STAGES:
        raise ValueError(f"Неизвестная модель {model!r}. Доступны: {', '.join(MODEL_STAGES)}")
    mode = training_mode(partition)
    ks = ranking_options(ks, negative_samples, seed)
    manifest = None
    if source is None:
        if model is None:
            raise ValueError("Укажите путь к NPZ или имя модели")
        path = (latest(dataset.root / "trained" / model / mode, dataset.name) / MODEL_FILE).resolve()
        manifest = checked_manifest(path.parent, (MODEL_FILE,))
        if not manifest:
            if not path.is_file():
                raise FileNotFoundError(f"Нет входного файла: {path}. Сначала запустите pipeline.train.")
            raise ValueError(f"{path}: опубликованная модель изменилась. Повторно запустите pipeline.train.")
        record = manifest["files"][MODEL_FILE]
        signature, model_version = record["local"], {"sha256": record["sha256"]}
    else:
        path, signature, model_version = input_version(Path(source), "train")

    with np.load(path, allow_pickle=False) as arrays:
        metadata = json.loads(arrays["metadata"].item())
        if (not isinstance(metadata, dict) or metadata.get("version") != TRAIN_VERSION
                or metadata.get("mode") != mode or metadata.get("dataset") != dataset.name):
            raise ValueError(f"{path}: для {dataset.name}/{partition} нужен артефакт обучения в режиме {mode}")
        name = metadata.get("model")
        if name not in MODEL_STAGES or (model is not None and name != model):
            raise ValueError(f"{path}: тип сохранённой модели не совпадает с выбранной моделью или не поддерживается")
        if manifest is not None:
            training_recipe = {key: value for key, value in metadata.items() if key != "training_seconds"}
            if manifest.get("recipe") != training_recipe:
                raise ValueError(f"{path}: опубликованная модель изменилась. Повторно запустите pipeline.train.")

        holdout = published_split(dataset) if holdout is None else holdout
        train = training_inputs(holdout, dataset, partition)
        if metadata["inputs"] != {part: version for part, (_, _, version) in train.items()}:
            raise ValueError(f"{path}: модель обучена на другом разбиении")
        heldout, holdout_signature, holdout_version = input_version(getattr(holdout, partition), "split")
        threshold = rating_threshold({}, metadata["min_rating"])
        settings = {"partition": partition, "k": ks, "negative_samples": negative_samples, "seed": seed}
        recipe = {"version": EVALUATION_VERSION, "model": model_version, "holdout": holdout_version,
                  "validation_start": holdout.validation_start, "test_start": holdout.test_start,
                  "numpy": np.__version__, "polars": pl.__version__, **settings}

        def build(work: Path, report: _Progress) -> None:
            report("подготовка истории и релевантных товаров")
            shape, history, relevant, positive_pairs = evaluation_data(
                [train_path for train_path, _, _ in train.values()], heldout, threshold)
            report(f"загрузка {path.name}")
            score = MODEL_STAGES[name].scorer(arrays, shape)
            with threadpool_limits(limits=1, user_api="blas"):
                count, metrics = ranking_metrics(score, shape, history, relevant, ks, negative_samples, seed,
                                                 report=report)
            write_json(work / METRICS_FILE, {
                "dataset": dataset.name, "model": name, "model_file": str(path),
                **settings, "training": metadata["training"], "training_seconds": metadata["training_seconds"],
                "min_rating": threshold,
                "users_evaluated": count, "items_in_catalog": shape[1], "positive_pairs_in_holdout": positive_pairs,
                "eligible_positive_pairs": relevant.height, "metrics": metrics,
            })

        inputs = {path: signature, heldout: holdout_signature}
        inputs.update({train_path: local for train_path, local, _ in train.values()})
        return materialize(
            dataset.root / "runs" / name / mode, dataset.name, recipe, (METRICS_FILE,), build, inputs,
            publish=publish, label=f"runs/{name}/{partition}", progress=progress,
        ) / METRICS_FILE


def plot_model_metrics(
    dataset: DatasetRef, model: str, *, partition: Partition = "validation",
    report: Path | str | None = None, ax: "Axes | None" = None,
) -> "Axes":
    """Построить три кривые для одной пары датасет — модель.

    По умолчанию используется опубликованный отчёт. report позволяет указать свой metrics.json.
    """
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    if model not in MODEL_STAGES:
        raise ValueError(f"Неизвестная модель {model!r}. Доступны: {', '.join(MODEL_STAGES)}")
    config = load_dataset(dataset)
    folder = config.root / "runs" / model / training_mode(partition)
    path = Path(report) if report is not None else latest(folder, config.name) / METRICS_FILE
    data = read_json(path)
    ks = sorted(data.get("k", ()))
    metrics = data.get("metrics", {})

    show = ax is None
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 3.6), layout="constrained")
    ax.set(title=f"{config.name} · {model} · {partition}", xlabel="K", xticks=ks, ylim=(0, 1))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(axis="y", alpha=0.25)

    message = ""
    if not path.is_file():
        message = "Нет отчёта"
    elif not ks or any(f"{name}@{k}" not in metrics for name in METRIC_NAMES for k in ks):
        message = "Нужно обновить отчёт"
    elif all(metrics[f"{name}@{k}"] is None for name in METRIC_NAMES for k in ks):
        message = "Нет оценённых пользователей"

    if message:
        ax.text(0.5, 0.5, message, transform=ax.transAxes, ha="center", va="center")
    else:
        for index, name in enumerate(METRIC_NAMES):
            ax.plot(ks, [metrics[f"{name}@{k}"] for k in ks], color=f"C{index}",
                    marker=("o", "s", "^")[index], label=f"{name}@K")
        if show:
            ax.legend()
    if show:
        plt.show()
    return ax


def plot_metrics(*, dataset: DatasetRef | None = None, partition: Partition = "validation") -> "Figure":
    """Показать матрицу метрик. Строки — датасеты, столбцы — модели."""
    from matplotlib import pyplot as plt

    datasets = select_datasets(()) if dataset is None else [load_dataset(dataset)]
    models = tuple(MODEL_STAGES)
    figure, axes = plt.subplots(
        len(datasets), len(models), figsize=(4 * len(models), 2.8 * len(datasets) + 0.6),
        squeeze=False, sharey=True, layout="constrained",
    )
    for row, config in enumerate(datasets):
        for column, model in enumerate(models):
            ax = plot_model_metrics(config, model, partition=partition, ax=axes[row, column])
            ax.set(title=model if row == 0 else "", ylabel=config.name if column == 0 else "",
                   xlabel="K" if row == len(datasets) - 1 else "")

    handles = next((list(ax.lines) for ax in axes.flat if ax.lines), [])
    if handles:
        figure.legend(handles=handles, loc="outside lower center", ncols=len(METRIC_NAMES))
    figure.suptitle(f"Метрики ранжирования · {partition}")
    plt.show()
    return figure


if __name__ == "__main__":
    raise SystemExit(run_cli(
        __doc__, evaluate, models=MODEL_STAGES, per_model=True, input_arg="model-file",
        partition=True, ranking=True, progress=True,
        bind_dataset=lambda dataset: {"holdout": published_split(dataset)},
    ))
