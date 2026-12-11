"""Проверка и загрузка файлов датасета."""

import json
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from pipeline.datasets import DatasetRef, SourceFile, get_dataset
from pipeline.tools.files import file_signature, locked, sha256


CHUNK_SIZE = 64 * 1024**2
RETRIES = 12
WORKERS = 8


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


def verified(root: Path, path: Path, source: SourceFile) -> bool:
    """Уже проверенный исходник из старого журнала не нужно перечитывать."""
    local = file_signature(path)
    if not local or local["size"] != source.size:
        return False
    journal = root / "raw/verified.json"
    require_plain_path(journal)
    if journal.exists():
        try:
            index = json.loads(journal.read_text(encoding="utf-8"))
            known = index["files"][source.path]
            if index["version"] == 1 and known == {"size": source.size, "sha256": source.sha256, "local": local}:
                return True
        except (ValueError, KeyError, TypeError):
            pass
    return sha256(path) == source.sha256 and file_signature(path) == local


def ensure_file(root: Path, source: SourceFile) -> Path:
    """Пропустить целый файл или докачать и проверить его перед заменой."""
    path = raw_path(root, source.path)
    size, digest = source.size, source.sha256
    if (type(size) is not int or size <= 0 or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)):
        raise ValueError("Проверьте размер и SHA-256 в описании датасета")
    path.parent.mkdir(parents=True, exist_ok=True)
    with locked(path.parent):
        if verified(root, path, source):
            return path
        partial = path.with_suffix(f".{digest[:16]}.part")
        require_plain_path(partial)
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > size:
            partial.unlink()
            offset = 0
        show_progress(path, offset, size)
        while True:
            download_file(source.url, partial, size)
            if partial.stat().st_size == size and sha256(partial) == digest:
                partial.replace(path)
                return path
            partial.unlink(missing_ok=True)
            if not offset:
                raise ValueError(f"Размер или SHA-256 скачанного файла отличается от описания датасета: {path}")
            offset = 0


def download(dataset: DatasetRef) -> Path:
    """Для обучения нужны только отзывы."""
    config = get_dataset(dataset)
    if config.reviews is None:
        raise ValueError(f"{config.name}: укажите источник отзывов")
    return ensure_file(config.root, config.reviews)
