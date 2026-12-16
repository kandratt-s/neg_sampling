"""Проверка и загрузка файлов датасета."""

import json
import os
import random
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from itertools import batched
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from pipeline.datasets import DatasetRef, SourceFile, get_dataset
from pipeline.tools.files import file_signature, locked, sha256
from pipeline.tools.progress import Progress


CHUNK_SIZE = 64 * 1024**2
RETRIES = 12
WORKERS = 2


class IncompleteDownload(Exception):
    pass


def show_progress(path: Path, offset: int, size: int) -> None:
    """Вывести в stderr объём полученных и ожидаемых данных в МиБ."""
    print(f"{path.name}: {offset / 1024**2:.0f} / {size / 1024**2:.0f} МиБ",
          file=sys.stderr, flush=True)


def _copy_response(response, path: Path, size: int, *, append: bool) -> None:
    """Записать ровно запрошенные байты, оставив полученную часть при обрыве."""
    is_range = getattr(response, "status", None) == 206
    started = time.monotonic()
    received = 0
    with path.open("ab" if append else "wb") as target:
        while received < size:
            chunk = response.read(min(size - received, 1024**2))
            if not chunk:
                raise IncompleteDownload("Соединение оборвалось до конца файла или диапазона")
            target.write(chunk)
            received += len(chunk)
            elapsed = time.monotonic() - started
            if is_range and received < size and elapsed > 20 and received < elapsed * 256 * 1024:
                raise IncompleteDownload("Слишком низкая скорость передачи")


def download_chunk(url: str, partial: Path, offset: int, end: int, size: int, start: int) -> None:
    """Проверить ответ на запрос диапазона и продолжить запись с нужного байта."""
    if urlsplit(url).hostname == "huggingface.co":
        # Для каждого диапазона нужен отдельный редирект CDN.
        separator = "&" if "?" in url else "?"
        url += f"{separator}pipeline_range={offset}-{end}"
    request = Request(url, headers={"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"})
    with urlopen(request, timeout=60) as response:
        status = getattr(response, "status", None)
        if status == 206:
            if response.headers.get("Content-Range") != f"bytes {offset}-{end}/{size}":
                raise IncompleteDownload("Сервер вернул другой диапазон байтов")
            _copy_response(response, partial, end - offset + 1, append=offset > start)
        elif start == 0 and end == size - 1 and status in (200, None):
            # Сервер без Range присылает файл целиком.
            _copy_response(response, partial, size, append=False)
        else:
            raise IncompleteDownload(f"Неожиданный ответ сервера: {status}")


def _size(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0


def _retry_after(error: HTTPError) -> float:
    """Retry-After может содержать число секунд или дату HTTP."""
    value = (error.headers or {}).get("Retry-After", "").strip()
    if value.isdecimal():
        return float(value)
    try:
        return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
    except (TypeError, ValueError, OverflowError):
        return 0.0


@dataclass(frozen=True)
class _Range:
    path: Path
    start: int
    end: int


@dataclass
class _Download:
    url: str
    size: int
    workers: int = WORKERS

    def fetch(self, part: _Range) -> Exception | None:
        """Одна попытка. Временные ошибки обрабатываются вместе после завершения запросов."""
        offset = part.start + _size(part.path)
        if offset > part.end + 1:
            raise IncompleteDownload(f"Размер части превышает размер диапазона: {part.path}")
        if offset == part.end + 1:
            return None
        try:
            download_chunk(self.url, part.path, offset, part.end, self.size, part.start)
        except HTTPError as error:
            if error.code not in (408, 429) and error.code < 500:
                raise
            error.close()
            return error
        except (URLError, HTTPException, TimeoutError, ConnectionError, IncompleteDownload) as error:
            return error
        return None

    def pause(self, errors: list[Exception], failures: int) -> None:
        limits = [e for e in errors if isinstance(e, HTTPError) and e.code == 429]
        if limits:
            self.workers = 1
            reason = "HTTP 429 · сервер ограничил частоту запросов · продолжим в один поток"
            delay = max(_retry_after(e) for e in limits) or min(30 * 2 ** (failures - 1), 300)
        else:
            reason = str(errors[0])
            delay = min(2 ** failures, 30)
        delay += random.uniform(0.5, 2.0)
        print(f"{reason} · общая пауза {delay:.1f} с", file=sys.stderr, flush=True)
        time.sleep(delay)

    def complete(self, parts: tuple[_Range, ...], pool: ThreadPoolExecutor | None = None) -> None:
        """Не запускать следующую группу до завершения текущей и общей паузы."""
        failures = 0
        pending = list(parts)
        while pending:
            batch = pending[:self.workers]
            before = sum(_size(part.path) for part in batch)
            results = pool.map(self.fetch, batch) if pool else map(self.fetch, batch)
            errors = []
            for part, error in zip(batch, results, strict=True):
                if error is None:
                    pending.remove(part)
                else:
                    errors.append(error)
            if not errors:
                failures = 0
                continue
            received = sum(_size(part.path) for part in batch)
            failures = 1 if received > before else failures + 1
            if failures >= RETRIES:
                offset = pending[0].start + _size(pending[0].path)
                raise RuntimeError(f"Загрузка остановилась на байте {offset} после {failures} попыток · "
                                   f"{errors[0]}") from errors[0]
            self.pause(errors, failures)


def _append_piece(target, piece: Path, start: int) -> None:
    """Откатить неполную запись, чтобы докачка продолжилась с границы блока."""
    try:
        with piece.open("rb") as stream:
            shutil.copyfileobj(stream, target, 1024**2)
        target.flush()
    except BaseException:
        target.truncate(start)
        raise
    piece.unlink()


def download_file(url: str, partial: Path, size: int, *, progress: bool = False) -> None:
    """Скачать блоки Hugging Face параллельно и собрать их в исходном порядке."""
    transfer = _Download(url, size)
    if urlsplit(url).hostname != "huggingface.co":
        transfer.complete((_Range(partial, 0, size - 1),))
        return

    prefix = _size(partial)
    if prefix == size:
        return
    pieces = partial.with_suffix(".chunks")
    require_plain_path(pieces)
    pieces.mkdir(exist_ok=True)
    next_block = (prefix // CHUNK_SIZE + 1) * CHUNK_SIZE
    starts = [prefix, *range(next_block, size, CHUNK_SIZE)]

    def ranges():
        for start in starts:
            end = min((start // CHUNK_SIZE + 1) * CHUNK_SIZE, size) - 1
            piece = pieces / f"{end}.{start}"
            require_plain_path(piece)
            yield _Range(piece, start, end)

    with ThreadPoolExecutor(max_workers=WORKERS) as pool, partial.open("ab") as target:
        for parts in batched(ranges(), WORKERS):
            transfer.complete(parts, pool)
            for part in parts:
                _append_piece(target, part.path, part.start)
                if progress and (target.tell() == size or part.start // CHUNK_SIZE % 4 == 3):
                    show_progress(partial, target.tell(), size)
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


def verified(root: Path, path: Path, source: SourceFile, report: Progress = Progress("raw")) -> bool:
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
    with report.step(f"Проверка SHA-256 · {path.name}"):
        return sha256(path) == source.sha256 and file_signature(path) == local


def _download_verified(path: Path, source: SourceFile, report: Progress) -> None:
    partial = path.with_suffix(f".{source.sha256[:16]}.part")
    require_plain_path(partial)
    prefix = _size(partial)
    if prefix > source.size:
        partial.unlink()
        prefix = 0
    while True:
        if report.enabled:
            show_progress(path, prefix, source.size)
        with report.step(f"Загрузка {path.name}"):
            download_file(source.url, partial, source.size, progress=report.enabled)
        with report.step(f"Проверка SHA-256 после загрузки · {path.name}"):
            valid = _size(partial) == source.size and sha256(partial) == source.sha256
        if valid:
            partial.replace(path)
            return
        partial.unlink(missing_ok=True)
        if not prefix:
            raise ValueError(f"Размер или SHA-256 скачанного файла отличается от описания датасета: {path}")
        prefix = 0  # Повреждённое начало. Один раз повторить загрузку с нуля.


def ensure_file(root: Path, source: SourceFile, *, report: Progress = Progress("raw")) -> Path:
    """Вернуть проверенный локальный файл или загрузить новую копию."""
    path = raw_path(root, source.path)
    if (type(source.size) is not int or source.size <= 0 or not isinstance(source.sha256, str)
            or not re.fullmatch(r"[0-9a-f]{64}", source.sha256)):
        raise ValueError("Проверьте размер и SHA-256 в описании датасета")
    path.parent.mkdir(parents=True, exist_ok=True)
    report(f"Проверка {path.name} · {source.size / 1024**3:.2f} ГиБ")
    with locked(path.parent):
        if verified(root, path, source, report):
            report("Использую локальный файл")
        else:
            _download_verified(path, source, report)
    return path


def download(dataset: DatasetRef, *, progress: bool = False) -> Path:
    """Для обучения нужны только отзывы."""
    config = get_dataset(dataset)
    if config.reviews is None:
        raise ValueError(f"{config.name}: укажите источник отзывов")
    root = Path(os.environ.get("NEG_SAMPLING_DATA_ROOT", config.root))
    return ensure_file(root, config.reviews, report=Progress(config.name, progress))
