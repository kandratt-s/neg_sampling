"""Версии входов, кэш этапов и публикация артефактов."""

import hashlib
import json
import os
import sys
import tempfile
from collections.abc import Callable, Collection, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Thread
from time import perf_counter
from typing import Any, Self

from tqdm import tqdm

from .files import FileSignature, atomic_path, file_signature, locked, read_json, sha256, write_json


VersionedInput = tuple[Path, FileSignature, dict[str, Any]]


def update_link(link: Path, target: Path) -> None:
    """Атомарно переключить относительную ссылку на новую директорию."""
    link.parent.mkdir(parents=True, exist_ok=True)
    relative = Path(os.path.relpath(target, link.parent))
    if link.is_symlink() and link.readlink() == relative:
        return
    if link.exists() and not link.is_symlink():
        raise FileExistsError(f"Путь для ссылки занят: {link}")
    with atomic_path(link) as staged:
        staged.symlink_to(relative, target_is_directory=True)


def latest(parent: Path, dataset: str) -> Path:
    """Вернуть путь ссылки на опубликованный комплект датасета."""
    return parent / "by-dataset" / dataset


def _valid_record(record: Any, signature: FileSignature | None) -> bool:
    """Сверить локальную подпись файла и наличие контрольной суммы в записи."""
    return (signature is not None and isinstance(record, dict) and record.get("local") == signature
            and isinstance(record.get("sha256"), str) and len(record["sha256"]) == 64)


def input_version(path: Path, producer: str) -> VersionedInput:
    """Зафиксировать вход. У артефакта с действующей подписью брать версию из его манифеста."""
    path = path.resolve()
    signature = file_signature(path)
    if signature is None:
        raise FileNotFoundError(f"Нет входного файла: {path}. Сначала запустите pipeline.{producer}.")
    if producer != "download":
        files = read_json(path.parent / "manifest.json").get("files")
        record = files.get(path.name) if isinstance(files, dict) else None
        if _valid_record(record, signature):
            return path, signature, {"sha256": record["sha256"]}
    return path, signature, {"path": str(path), "local": signature}


def checked_manifest(
    folder: Path, outputs: Collection[str], *, recipe: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Вернуть манифест комплекта, если записи соответствуют файлам и заданному рецепту."""
    manifest = read_json(folder / "manifest.json")
    files = manifest.get("files")
    if recipe is not None and manifest.get("recipe") != recipe:
        return {}
    if (not isinstance(files, dict) or set(files) != set(outputs)
            or not all(_valid_record(record, file_signature(folder / name)) for name, record in files.items())):
        return {}
    return manifest


def _check_inputs(inputs: Mapping[Path, FileSignature], when: str) -> None:
    """Прервать этап, если подпись хотя бы одного входного файла изменилась."""
    for path, signature in inputs.items():
        if file_signature(path) != signature:
            raise RuntimeError(f"Вход изменился {when} подготовки: {path}")


@dataclass(frozen=True)
class _Progress:
    label: str
    enabled: bool = False

    def __call__(self: Self, message: str) -> None:
        """Вывести сообщение этапа в stderr при включённом прогрессе."""
        if self.enabled:
            tqdm.write(f"{self.label}: {message}", file=sys.stderr)
            sys.stderr.flush()

    @contextmanager
    def monitor(self: Self) -> Iterator[None]:
        """Сообщать прошедшее время, пока выполняется этап."""
        if not self.enabled:
            yield
            return
        started = perf_counter()
        finished = Event()

        def heartbeat() -> None:
            """Печатать статус каждые 30 секунд до сигнала завершения."""
            while not finished.wait(30):
                self(f"этап выполняется — прошло {perf_counter() - started:.0f} с")

        worker = Thread(target=heartbeat, daemon=True)
        worker.start()
        try:
            yield
        finally:
            finished.set()
            worker.join()


def materialize(
    parent: Path, dataset: str, recipe: dict[str, Any], outputs: Collection[str],
    build: Callable[[Path, _Progress], None], inputs: Mapping[Path, FileSignature], *,
    publish: bool = True, label: str | None = None, progress: bool = False,
) -> Path:
    """Переиспользовать проверенный комплект или собрать его во временном каталоге.

    Хеш recipe определяет ключ кэша. Входы проверяются по локальным подписям.
    При publish=True ссылка by-dataset переключается на готовый комплект.
    Возвращается путь к каталогу конкретной версии артефакта.
    """
    name = f"{label or parent.name}/{dataset}"
    key = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    versions = parent / "versions" / dataset / key
    versions.mkdir(parents=True, exist_ok=True)
    report = _Progress(name, enabled=progress)
    on_wait = (lambda: report("ожидание другого запуска этого этапа")) if report.enabled else None
    with locked(versions.parent / ".lock", on_wait=on_wait):
        _check_inputs(inputs, "до начала")
        pointer = versions / "current"
        folder = pointer.resolve()
        if checked_manifest(folder, outputs, recipe=recipe):
            action = "пропуск"
        else:
            with tempfile.TemporaryDirectory(dir=versions, prefix=".tmp-") as temp, report.monitor():
                work = Path(temp) / "result"
                work.mkdir()
                build(work, report)
                report("проверка контрольных сумм")
                files = {name: {"sha256": sha256(work / name), "local": file_signature(work / name)}
                         for name in outputs}
                write_json(work / "manifest.json", {"recipe": recipe, "files": files})
                _check_inputs(inputs, "во время")
                # Результат имеет постоянный путь: читатели предыдущей версии могут закончить работу.
                folder = versions / Path(temp).name.replace(".tmp-", "result-", 1)
                work.rename(folder)
                update_link(pointer, folder)
            action = "готово"
        if publish:
            alias = latest(parent, dataset)
            update_link(alias, folder)
        else:
            alias = folder
        print(f"{name}: {action} — {alias}", flush=True)
    return folder
