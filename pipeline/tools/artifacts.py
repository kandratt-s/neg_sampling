"""Публикация комплектов Parquet и моделей после успешного расчёта."""

import sys
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

from pipeline.datasets import Dataset
from pipeline.split import PARTS
from .files import locked


@dataclass(frozen=True)
class _Progress:
    label: str
    enabled: bool = False

    def __call__(self, message: str) -> None:
        if self.enabled:
            tqdm.write(f"{self.label}: {message}", file=sys.stderr)


@contextmanager
def outputs(datasets: Sequence[Dataset]) -> Iterator[dict[Path, Path]]:
    """Подготовить результаты во временных папках. При ошибке вернуть предыдущие."""
    from pipeline.models import MODELS

    targets = [dataset.folder for dataset in datasets]
    if not targets:
        raise ValueError("Выберите хотя бы один датасет")
    with ExitStack() as stack:
        staged = {}
        for target in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            work = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=target.parent)))
            staged[target] = work / "new"
        yield staged

        allowed = {f"{part}.parquet" for part in PARTS} | {f"{name}.npz" for name in MODELS}
        for parent in sorted({target.parent for target in targets}):
            stack.enter_context(locked(parent))
        with ExitStack() as rollback:
            for target, new in staged.items():
                if target.is_symlink() or (target.exists() and any(
                    f.name not in allowed or not f.is_file() or f.is_symlink() for f in target.iterdir()
                )):
                    raise FileExistsError(f"Неизвестные файлы в папке результатов: {target}")
                if target.exists():
                    old = target.rename(new.with_name("old"))
                    rollback.callback(old.rename, target)
                new.rename(target)
                rollback.callback(target.rename, new)
            rollback.pop_all()
