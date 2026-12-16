"""Сравнение тестовых метрик по моделям и датасетам."""

import json
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from pipeline.datasets.amazon import AMAZON_ROOT
from pipeline.tools.artifacts import METRICS_FILE


ARTIFACTS = AMAZON_ROOT / "artifacts"
_PROTOCOL_FIELDS = (
    "dataset", "split_method", "partition", "validation_start", "test_start", "reviews_sha256",
    "core_n", "min_rating", "items_in_catalog", "users_evaluated",
)
METRICS = ("NDCG", "Recall", "Coverage")
LABELS = {"als": "ALS", "item_knn": "Item-KNN", "popularity": "POP"}


def _records(source):
    if isinstance(source, (str, Path)):
        folder = Path(source)
        paths = [folder] if folder.is_file() else sorted(folder.glob(f"*/{METRICS_FILE}"))
        if not paths:
            raise FileNotFoundError(f"Нет файлов {folder}/*/{METRICS_FILE}")
        for path in paths:
            with path.open(encoding="utf-8") as file:
                for line in file:
                    if line.strip():
                        yield json.loads(line)
    else:
        for reports in source.values():
            if isinstance(reports, dict):
                for report in reports.values():
                    yield report.data
            else:
                yield reports.data


def _collect(source, group, k):
    rows, protocols = {}, {}
    for record in _records(source):
        if record["partition"] != "test":
            continue
        dataset, model = record["dataset"], record["model"]
        protocol = tuple(record.get(key) for key in _PROTOCOL_FIELDS)
        if protocols.setdefault(dataset, protocol) != protocol:
            raise ValueError(f"{dataset} · несопоставимые условия оценки")
        models = rows.setdefault(dataset, {})
        if model in models:
            raise ValueError(f"{dataset} · повторный результат {model}")
        try:
            metrics = record["metrics"] if group == "all" else record["groups"][group]["metrics"]
            ks = sorted(int(key.removeprefix("NDCG@")) for key in metrics if key.startswith("NDCG@"))
            if not ks or (k is not None and k not in ks):
                raise ValueError(f"{dataset} / {model} · доступны K={ks}, запрошено K={k}")
            models[model] = ks, [[metrics[f"{name}@{n}"] for n in ks] for name in METRICS]
        except KeyError as error:
            raise ValueError(f"{dataset} / {model} · нет данных для группы {group} или метрики {error}") from error
    if not rows:
        raise ValueError("Нет завершённых замеров на test")
    return rows


def plot_metrics(source=ARTIFACTS, *, group: str = "all", k: int | None = None) -> Figure:
    """Столбцы — датасеты, строки — метрики, линии — модели. Параметр k выделяет одну отсечку."""
    rows = _collect(source, group, k)
    datasets = sorted(rows)
    fig, axes = plt.subplots(len(METRICS), len(datasets), squeeze=False, sharey="row",
                             figsize=(max(5, 4 * len(datasets)), 9), layout="constrained")
    title = "Метрики ранжирования · test"
    fig.suptitle(title if group == "all" else f"{title} · {group}")
    handles = {}
    for col, dataset in enumerate(datasets):
        ticks = sorted({n for ks, _ in rows[dataset].values() for n in ks})
        axes[0, col].set_title(dataset.capitalize())
        axes[-1, col].set_xlabel("K")
        for row, ax in enumerate(axes[:, col]):
            ax.set_xticks(ticks)
            ax.grid(axis="y", alpha=0.3)
            if k is not None:
                ax.axvspan(k - 0.4, k + 0.4, alpha=0.1)
            for name, (ks, curves) in sorted(rows[dataset].items()):
                values = curves[row]
                if all(value is None for value in values):
                    continue
                line, = ax.plot(ks, values, marker="o", label=LABELS.get(name, name))
                handles[name] = line
            if not ax.lines:
                ax.text(0.5, 0.5, "Нет данных", transform=ax.transAxes, ha="center")

    for metric, ax in zip(METRICS, axes[:, 0]):
        ax.set_ylabel(f"{metric}@K")
    if handles:
        fig.legend(handles=[handles[name] for name in sorted(handles)],
                   loc="outside lower center", ncols=len(handles))
    return fig
