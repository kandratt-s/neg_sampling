"""Файловые операции для загрузчика и кэша этапов."""

import fcntl
import hashlib
import json
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from stat import S_ISREG
from typing import Any


FileSignature = dict[str, int]


def sha256(path: Path) -> str:
    """Посчитать SHA-256 по содержимому файла."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_signature(path: Path) -> FileSignature | None:
    """Вернуть локальные признаки обычного файла для быстрой проверки кэша."""
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    if not S_ISREG(info.st_mode):
        return None
    return {
        "size": info.st_size,
        "mtime_ns": info.st_mtime_ns,
        "ctime_ns": info.st_ctime_ns,
        "device": info.st_dev,
        "inode": info.st_ino,
    }


@contextmanager
def locked(path: Path, *, on_wait: Callable[[], None] | None = None) -> Iterator[None]:
    """Удерживать файловую блокировку. on_wait вызывается, если она уже занята."""
    with path.open("a") as stream:
        if on_wait is None:
            fcntl.flock(stream, fcntl.LOCK_EX)
        else:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                on_wait()
                fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def read_json(path: Path) -> dict[str, Any]:
    """Прочитать JSON-объект. Для отсутствующего или некорректного файла вернуть пустой словарь."""
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}
    return result if isinstance(result, dict) else {}


@contextmanager
def atomic_path(path: Path) -> Iterator[Path]:
    """Подготовить файл или ссылку рядом с целью и заменить её после успешной записи."""
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        yield staged
        staged.replace(path)


def write_json(path: Path, data: dict[str, Any]) -> None:
    """Атомарно записать словарь в JSON с кодировкой UTF-8."""
    with atomic_path(path) as staged:
        staged.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
