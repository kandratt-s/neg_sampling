"""Публикация результатов по мере готовности финальных моделей."""

import json
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from pipeline.datasets import Dataset
from pipeline.models import MODELS
from pipeline.split import PARTS
from pipeline.train import TrainedModel
from .files import locked
from .progress import Progress


METRICS_FILE = "metrics.jsonl"
OUTPUT_FILES = {f"{part}.parquet" for part in PARTS} | {f"{name}.npz" for name in MODELS} | {METRICS_FILE}


def _check_destination(folder: Path) -> None:
    """Разрешить замену только папки с результатами пайплайна."""
    if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
        raise FileExistsError(f"Недопустимый путь к результатам: {folder}")
    if folder.exists():
        for path in folder.iterdir():
            if path.name not in OUTPUT_FILES or path.is_symlink() or not path.is_file():
                raise FileExistsError(f"Неизвестный файл в папке результатов: {path}")


class Artifacts:
    def __init__(self, dataset: Dataset, work: Path, progress: bool):
        self.target = dataset.folder
        self.work = work
        self.folder = work / "new"
        self.report = Progress(dataset.name, progress)
        self.records: list[str] = []

    def record(self, data: dict) -> None:
        """Заменять небольшой JSONL целиком, не оставляя оборванной последней строки."""
        self.records.append(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
        path = self.work / METRICS_FILE
        path.write_text("".join(self.records), encoding="utf-8")
        path.replace(self.folder / path.name)
        # На чистом запуске даже незавершённый подбор оставляет измерения.
        if self.folder != self.target and not self.target.exists():
            self._publish()
        if data["partition"] == "test":
            self.report(f'{data["model"]} · метрики test сохранены в {self.folder / path.name}')

    def save_model(self, fitted: TrainedModel) -> None:
        """Сохранить веса до оценки и при необходимости заменить прежний комплект."""
        fitted.save(self.work, progress=self.report.enabled)
        path = self.work / f"{fitted.model.NAME}.npz"
        path.replace(self.folder / path.name)
        if self.folder != self.target:
            self._publish()
        self.report(f"Результаты сохранены · {self.target / path.name}")

    def _publish(self) -> None:
        _check_destination(self.target)
        old = self.work / "old"
        if self.target.exists():
            self.target.rename(old)
        try:
            self.folder.rename(self.target)
        except BaseException:
            if old.exists():
                old.rename(self.target)
            raise
        self.folder = self.target


@contextmanager
def outputs(dataset: Dataset, *, progress: bool = False) -> Iterator[Artifacts]:
    """Не смешивать разбиения и модели параллельных запусков."""
    parent = dataset.folder.parent
    parent.mkdir(parents=True, exist_ok=True)
    with locked(parent), tempfile.TemporaryDirectory(dir=parent, prefix=".staging-") as work:
        _check_destination(dataset.folder)
        yield Artifacts(dataset, Path(work), progress)
