"""Загрузить сохранённые модели и посчитать Recall@K, NDCG@K и Coverage@K."""

import json
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

if not __package__:  # python pipeline/evaluate.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from pipeline.ranking import METRIC_NAMES, evaluation_data, ranking_metrics, ranking_options
from pipeline.ranking import sample_candidates as sample_candidates
from pipeline.split import Partition, Split, published_split, training_inputs, training_mode
from pipeline.tools.artifacts import _Progress, checked_manifest, input_version, latest, materialize
from pipeline.tools.cli import run_cli, select_datasets
from pipeline.tools.configs import DatasetRef, load_dataset, rating_threshold
from pipeline.tools.files import read_json, write_json
from pipeline.train import MODEL_FILE, MODEL_STAGES, TRAIN_VERSION


if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


METRICS_FILE = "metrics.json"
EVALUATION_VERSION = 2
DEFAULT_KS = (3, 5, 10, 15, 20, 25, 30)
DEFAULT_NEGATIVE_SAMPLES = 100
DEFAULT_SEED = 42


def evaluate(
    source: Path | str | None = None, holdout: Split | None = None, *, dataset: DatasetRef | None = None,
    model: str | None = None, partition: Partition = "validation", ks: Iterable[int] = DEFAULT_KS,
    negative_samples: int = DEFAULT_NEGATIVE_SAMPLES, seed: int = DEFAULT_SEED,
    publish: bool = False, progress: bool = False,
) -> Path:
    """Оценить сохранённую модель на validation или test и вернуть путь к metrics.json.

    При source=None модель выбирается по имени из опубликованных артефактов.
    При holdout=None используется опубликованное разбиение.
    ks задаёт размеры топа, negative_samples ограничивает число фоновых товаров на пользователя,
    seed фиксирует их выборку. publish обновляет ссылку на отчёт, progress включает сообщения.
    """
    dataset = load_dataset(dataset, upstream=holdout.dataset if holdout else None)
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
        if (
            not isinstance(metadata, dict)
            or metadata.get("version") != TRAIN_VERSION
            or metadata.get("mode") != mode
            or metadata.get("dataset") != dataset.name
        ):
            raise ValueError(f"{path}: для {dataset.name}/{partition} нужен артефакт обучения в режиме {mode}")
        model_name = metadata.get("model")
        if model_name not in MODEL_STAGES or (model is not None and model_name != model):
            raise ValueError(f"{path}: тип сохранённой модели не совпадает с выбранной моделью или не поддерживается")
        if manifest is not None:
            training_recipe = {key: value for key, value in metadata.items() if key != "training_seconds"}
            if manifest.get("recipe") != training_recipe:
                raise ValueError(f"{path}: опубликованная модель изменилась. Повторно запустите pipeline.train.")

        holdout = published_split(dataset) if holdout is None else holdout
        training_files = training_inputs(holdout, dataset, partition)
        training_versions = {part: version for part, (_, _, version) in training_files.items()}
        if metadata["inputs"] != training_versions:
            raise ValueError(f"{path}: модель обучена на другом разбиении")
        holdout_path, holdout_signature, holdout_version = input_version(getattr(holdout, partition), "split")
        threshold = rating_threshold({}, metadata["min_rating"])
        settings = {"partition": partition, "k": ks, "negative_samples": negative_samples, "seed": seed}
        recipe = {
            "version": EVALUATION_VERSION,
            "model": model_version,
            "holdout": holdout_version,
            "validation_start": holdout.validation_start,
            "test_start": holdout.test_start,
            "numpy": np.__version__,
            "polars": pl.__version__,
            **settings,
        }

        def build(work: Path, report: _Progress) -> None:
            """Загрузить параметры модели, посчитать метрики и записать отчёт при промахе кэша."""
            report("подготовка истории и релевантных товаров")
            train_paths = [train_path for train_path, _, _ in training_files.values()]
            shape, history, relevant, positive_pairs = evaluation_data(train_paths, holdout_path, threshold)
            report(f"загрузка {path.name}")
            score = MODEL_STAGES[model_name].scorer(arrays, shape)
            with threadpool_limits(limits=1, user_api="blas"):
                user_count, metrics = ranking_metrics(
                    score, shape, history, relevant, ks, negative_samples, seed, report=report,
                )
            write_json(work / METRICS_FILE, {
                "dataset": dataset.name,
                "model": model_name,
                "model_file": str(path),
                **settings,
                "training": metadata["training"],
                "training_seconds": metadata["training_seconds"],
                "min_rating": threshold,
                "users_evaluated": user_count,
                "items_in_catalog": shape[1],
                "positive_pairs_in_holdout": positive_pairs,
                "eligible_positive_pairs": relevant.height,
                "metrics": metrics,
            })

        input_signatures = {path: signature, holdout_path: holdout_signature}
        input_signatures.update({train_path: local for train_path, local, _ in training_files.values()})
        return materialize(
            dataset.root / "runs" / model_name / mode, dataset.name, recipe, (METRICS_FILE,), build,
            input_signatures, publish=publish, label=f"runs/{model_name}/{partition}", progress=progress,
        ) / METRICS_FILE


def plot_model_metrics(
    dataset: DatasetRef, model: str, *, partition: Partition = "validation",
    report: Path | str | None = None, ax: "Axes | None" = None,
) -> "Axes":
    """Построить Recall@K, NDCG@K и Coverage@K для одной пары датасет — модель.

    report задаёт свой metrics.json. По умолчанию читается опубликованный отчёт.
    При переданном ax функция рисует на этой оси, иначе создаёт и показывает фигуру.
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

    metric_keys = [f"{name}@{k}" for name in METRIC_NAMES for k in ks]
    message = ""
    if not path.is_file():
        message = "Нет отчёта"
    elif not ks or any(key not in metrics for key in metric_keys):
        message = "Нужно обновить отчёт"
    elif all(metrics[key] is None for key in metric_keys):
        message = "Нет оценённых пользователей"

    if message:
        ax.text(0.5, 0.5, message, transform=ax.transAxes, ha="center", va="center")
    else:
        for index, name in enumerate(METRIC_NAMES):
            ax.plot(ks, [metrics[f"{name}@{k}"] for k in ks], color=f"C{index}",
                    marker=("o", "s", "^")[index], label=f"{name}@K")
    if show:
        if not message:
            ax.legend()
        plt.show()
    return ax


def plot_metrics(*, dataset: DatasetRef | None = None, partition: Partition = "validation") -> "Figure":
    """Показать матрицу метрик по сохранённым отчётам и вернуть фигуру Matplotlib.

    Строки соответствуют датасетам, столбцы — моделям. dataset ограничивает вывод одной строкой.
    """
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
