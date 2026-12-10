"""Проверка и загрузка файлов датасета: python -m pipeline.download [конфиги TOML]."""
import json
import re
import shutil
import sys
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

if not __package__:  # python pipeline/download.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.tools.cli import run_cli
from pipeline.tools.configs import DatasetConfig, DatasetRef, load_dataset
from pipeline.tools.files import FileSignature, file_signature, locked, read_json, sha256, write_json


CHUNK_SIZE = 64 * 1024**2
RETRIES = 12
WORKERS = 8
JOURNAL_VERSION = 1


@dataclass(frozen=True)
class Downloaded:
    dataset: DatasetConfig
    reviews: Path
    meta: Path | None
    review_signature: FileSignature = field(repr=False)


class IncompleteDownload(Exception):
    pass


def show_progress(path: Path, offset: int, size: int) -> None:
    """Вывести в stderr объём полученных и ожидаемых данных в МиБ."""
    print(f"{path.name}: {offset / 1024**2:.0f} / {size / 1024**2:.0f} МиБ",
          file=sys.stderr, flush=True)


def download_chunk(url: str, partial: Path, offset: int, end: int, size: int, start: int) -> None:
    """Дополнить часть файла байтами от offset до end включительно. start — начало этой части."""
    position = offset - start
    if urlsplit(url).hostname == "huggingface.co":
        # У каждого диапазона свой URL, чтобы CDN вернул подходящий редирект.
        separator = "&" if "?" in url else "?"
        url += f"{separator}pipeline_range={offset}-{end}"
    request = Request(url, headers={"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"})

    with urlopen(request, timeout=60) as response:
        status = getattr(response, "status", None)
        if status == 206:
            if response.headers.get("Content-Range") != f"bytes {offset}-{end}/{size}":
                raise IncompleteDownload("Сервер вернул другой диапазон байтов")
        elif start == 0 and end == size - 1 and status in (200, None):
            # Сервер без Range присылает файл целиком.
            offset = position = 0
        else:
            raise IncompleteDownload(f"Неожиданный ответ сервера: {status}")

        mode = "ab" if position else "wb"
        with partial.open(mode) as target:
            remaining = end - offset + 1
            started = time.monotonic()
            received = 0
            while remaining:
                chunk = response.read(min(remaining, 1024**2))
                if not chunk:
                    raise IncompleteDownload("Соединение оборвалось до конца файла или диапазона")
                target.write(chunk)
                remaining -= len(chunk)
                received += len(chunk)
                elapsed = time.monotonic() - started
                if remaining and status == 206 and elapsed > 20 and received < elapsed * 256 * 1024:
                    raise IncompleteDownload("Слишком низкая скорость передачи")


def download_range(url: str, partial: Path, start: int, end: int, size: int) -> None:
    """Повторять запрос оставшихся байтов диапазона, сохраняя уже записанную часть."""
    failures = 0
    while True:
        received = partial.stat().st_size if partial.exists() else 0
        offset = start + received
        if offset == end + 1:
            return

        try:
            download_chunk(url, partial, offset, end, size, start)
        except (URLError, HTTPException, TimeoutError, ConnectionError, IncompleteDownload) as error:
            if isinstance(error, HTTPError) and error.code not in (408, 429) and error.code < 500:
                raise
            current = partial.stat().st_size if partial.exists() else 0
            failures = 1 if current > received else failures + 1
            if failures >= RETRIES:
                raise RuntimeError(f"Загрузка остановилась на байте {start + current}: {partial}") from error
            delay = min(2**failures, 30)
            print(f"{partial.name}: {error}. Повтор через {delay} с.", file=sys.stderr, flush=True)
            time.sleep(delay)


def download_file(url: str, partial: Path, size: int) -> None:
    """Докачать временный файл. Для Hugging Face диапазоны загружаются параллельно."""
    if urlsplit(url).hostname != "huggingface.co":
        download_range(url, partial, 0, size - 1, size)
        return

    prefix = partial.stat().st_size if partial.exists() else 0
    if prefix == size:
        return
    pieces = partial.with_suffix(".chunks")
    require_plain_path(pieces)
    pieces.mkdir(exist_ok=True)
    # Первый диапазон может начинаться посередине блока, если .part уже существовал.
    starts = [prefix, *range((prefix // CHUNK_SIZE + 1) * CHUNK_SIZE, size, CHUNK_SIZE)]

    def fetch(start: int) -> Path:
        """Докачать отдельный диапазон до границы блока и вернуть путь к временному файлу."""
        end = min((start // CHUNK_SIZE + 1) * CHUNK_SIZE, size) - 1
        piece = pieces / str(end)
        # Имя части хранит конец блока. -start нужен при смене начального смещения.
        piece = piece.with_suffix(f".{start}")
        require_plain_path(piece)
        download_range(url, piece, start, end, size)
        return piece

    with ThreadPoolExecutor(max_workers=WORKERS) as pool, partial.open("ab") as target:
        futures = [(start, pool.submit(fetch, start)) for start in starts]
        try:
            for start, future in futures:
                piece = future.result()
                try:
                    with piece.open("rb") as stream:
                        shutil.copyfileobj(stream, target, 1024**2)
                    target.flush()
                except BaseException:
                    target.truncate(start)
                    raise
                piece.unlink()
                current = target.tell()
                if current == size or start // CHUNK_SIZE % 4 == 3:
                    show_progress(partial, current, size)
        finally:
            for _, future in futures:
                future.cancel()
    shutil.rmtree(pieces)


def require_plain_path(path: Path) -> None:
    """Отклонить символическую ссылку в пути к сырым данным или журналу."""
    if path.is_symlink():
        raise ValueError(f"Символьная ссылка в raw не поддерживается: {path}")


def raw_path(root: Path, configured: Path | str) -> Path:
    """Разрешить относительный путь внутри raw и проверить компоненты на символические ссылки."""
    relative = Path(configured)
    if (len(relative.parts) < 2 or relative.parts[0] != "raw" or ".." in relative.parts
            or relative.parts[1] in {"verified.json", "verified.jsonl", "verified.lock"}):
        raise ValueError(f"Нужен относительный путь к данным внутри raw/: {configured}")
    path = root
    for part in relative.parts:
        path = path / part
        require_plain_path(path)
    return path


def verify_content(path: Path, size: int, digest: str) -> FileSignature | None:
    """Сверить размер, SHA-256 и неизменность обычного файла при чтении.

    При успешной проверке вернуть локальную подпись файла, иначе вернуть None.
    """
    signature = file_signature(path)
    if (signature is not None and signature["size"] == size
            and sha256(path) == digest and file_signature(path) == signature):
        return signature
    return None


def migrate_legacy(root: Path) -> dict[str, Any]:
    """Перенести из старого журнала только записи, совпадающие с локальным файлом."""
    legacy = root / "raw/verified.jsonl"
    require_plain_path(legacy)
    try:
        lines = legacy.read_text(encoding="utf-8").splitlines()
    except (FileNotFoundError, UnicodeDecodeError):
        return {}
    files = {}
    for line in lines:
        try:
            old = json.loads(line)
            relative, digest = old["path"], old["sha256"]
            path = raw_path(root, relative)
            signature = file_signature(path)
            if (path.relative_to(root).as_posix() != relative or signature is None
                    or not re.fullmatch(r"[0-9a-f]{64}", digest)
                    or any(old.get(key) != value for key, value in signature.items())):
                continue
        except (ValueError, KeyError, TypeError):
            continue
        files[relative] = {
            "size": signature["size"], "sha256": digest, "local": signature,
        }
    return files


def journal_files(index: Path) -> dict[str, Any]:
    """Вернуть записи журнала текущей версии или пустой словарь при несовместимом формате."""
    require_plain_path(index)
    data = read_json(index)
    files = data.get("files")
    return files if data.get("version") == JOURNAL_VERSION and isinstance(files, dict) else {}


def write_journal(index: Path, files: dict[str, Any]) -> None:
    """Атомарно записать журнал проверенных файлов с номером версии формата."""
    write_json(index, {"version": JOURNAL_VERSION, "files": files})


def _ensure_file(root: Path, source: Mapping[str, Any]) -> tuple[Path, FileSignature]:
    """Получить путь и локальную подпись исходного файла из секции TOML.

    Переиспользовать проверенный файл, пока совпадают запись журнала и локальная подпись.
    При необходимости докачать временный файл, проверить SHA-256 и обновить журнал.
    """
    path = raw_path(root, source["path"])
    size, digest = source["size"], source["sha256"]
    if (type(size) is not int or size <= 0 or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)):
        raise ValueError("Проверьте размер и SHA-256 в конфиге")
    path.parent.mkdir(parents=True, exist_ok=True)
    file_lock = path.with_suffix(".download.lock")
    journal = root / "raw/verified.json"
    journal_lock = journal.with_suffix(".lock")
    for auxiliary in (file_lock, journal_lock, journal):
        require_plain_path(auxiliary)

    with locked(file_lock):
        with locked(journal_lock):
            if not journal.exists():
                write_journal(journal, migrate_legacy(root))
            relative = path.relative_to(root).as_posix()
            known = journal_files(journal).get(relative)
        local = file_signature(path)
        if (local is not None and local["size"] == size
                and known == {"size": size, "sha256": digest, "local": local}):
            print(f"{path.name}: пропуск — локальный файл проверен", flush=True)
            return path, local

        partial = path.with_suffix(f".{digest[:16]}.part")
        require_plain_path(partial)
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > size:
            partial.unlink()
            offset = 0
        show_progress(path, offset, size)
        while True:
            download_file(source["url"], partial, size)
            signature = verify_content(partial, size, digest)
            if signature is not None:
                break
            partial.unlink(missing_ok=True)
            if not offset:
                raise ValueError(f"Размер или SHA-256 скачанного файла отличается от конфига: {path}")
            print(f"{path.name}: неверный SHA-256, повтор с начала", file=sys.stderr, flush=True)
            offset = 0
        partial.replace(path)
        # Переименование меняет ctime. Остальные признаки файла должны совпасть.
        published = file_signature(path)
        if published is None or any(
            published[key] != signature[key] for key in ("size", "mtime_ns", "device", "inode")
        ):
            raise RuntimeError(f"Файл изменился после проверки: {path}")
        with locked(journal_lock):
            files = journal_files(journal)
            files[relative] = {"size": size, "sha256": digest, "local": published}
            write_journal(journal, files)
        print(f"{path.name}: готово — {path}", flush=True)
        return path, published


def ensure_file(root: Path, source: Mapping[str, Any]) -> Path:
    """Вернуть путь к исходному файлу после проверки или скачивания."""
    path, _ = _ensure_file(root, source)
    return path


def download(dataset: DatasetRef) -> Downloaded:
    """Проверить или скачать отзывы и метаданные, если они заданы в конфиге.

    Вернуть пути и подпись отзывов, по которой transform сверяет свой вход.
    """
    config = load_dataset(dataset)
    reviews, signature = _ensure_file(config.root, config.options["reviews"])
    meta = ensure_file(config.root, config.options["meta"]) if "meta" in config.options else None
    return Downloaded(config, reviews, meta, signature)


if __name__ == "__main__":
    raise SystemExit(run_cli(__doc__, download))
