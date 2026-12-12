"""Публикация комплектов Parquet и моделей после успешного расчёта."""

import tempfile
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path

from pipeline.datasets import Dataset
from pipeline.models import MODELS
from pipeline.split import PARTS
from .files import locked
from .progress import Progress


OUTPUT_FILES = {f"{part}.parquet" for part in PARTS} | {f"{name}.npz" for name in MODELS}


def _check_destination(folder: Path) -> None:
    """Разрешить замену только папки с результатами пайплайна."""
    if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
        raise FileExistsError(f"Недопустимый путь к результатам: {folder}")
    if folder.exists():
        for path in folder.iterdir():
            if path.name not in OUTPUT_FILES or path.is_symlink() or not path.is_file():
                raise FileExistsError(f"Неизвестный файл в папке результатов: {path}")


def _publish(staged: dict[Path, Path]) -> None:
    """Проверить все папки до первого перемещения, откатить изменения при ошибке."""
    with ExitStack() as locks:
        for parent in sorted({target.parent for target in staged}):
            locks.enter_context(locked(parent))
        for target in staged:
            _check_destination(target)

        with ExitStack() as rollback:
            for target, new in staged.items():
                if target.exists():
                    old = target.rename(new.with_name("old"))
                    rollback.callback(old.rename, target)
                new.rename(target)
                rollback.callback(target.rename, new)
            rollback.pop_all()


@contextmanager
def outputs(datasets: Sequence[Dataset], *, progress: bool = False) -> Iterator[dict[Path, Path]]:
    """Записывать результаты во временные папки до завершения всех расчётов."""
    with ExitStack() as stack:
        staged = {}
        for dataset in datasets:
            target = dataset.folder
            target.parent.mkdir(parents=True, exist_ok=True)
            work = stack.enter_context(tempfile.TemporaryDirectory(dir=target.parent))
            staged[target] = Path(work) / "new"
        yield staged
        report = Progress("Пайплайн", progress)
        with report.step("Публикация результатов"):
            _publish(staged)
        report("Результаты сохранены · " + ", ".join(str(path) for path in staged))
