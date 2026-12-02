"""Проверка и загрузка файлов датасета: python -m pipeline.download [конфиги TOML]."""
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

if __package__:
    from .common import config_paths, locked, matches, read_config
else:
    from common import config_paths, locked, matches, read_config


CHUNK_SIZE = 64 * 1024**2
RETRIES = 12
WORKERS = 8


class IncompleteDownload(Exception):
    pass


def show_progress(path, offset, size):
    print(f"{path.name}: {offset / 1024**2:.0f} / {size / 1024**2:.0f} МиБ",
          file=sys.stderr, flush=True)


def download_chunk(url, partial, offset, end, size, start):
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


def download_range(url, partial, start, end, size):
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


def download_file(url, partial, size):
    if urlsplit(url).hostname != "huggingface.co":
        download_range(url, partial, 0, size - 1, size)
        return

    prefix = partial.stat().st_size if partial.exists() else 0
    if prefix == size:
        return
    pieces = partial.with_suffix(".chunks")
    pieces.mkdir(exist_ok=True)
    # Первый диапазон может начинаться посередине блока, если .part уже существовал.
    starts = [prefix, *range((prefix // CHUNK_SIZE + 1) * CHUNK_SIZE, size, CHUNK_SIZE)]

    def fetch(start):
        end = min((start // CHUNK_SIZE + 1) * CHUNK_SIZE, size) - 1
        piece = pieces / str(end)
        # Имя части хранит конец блока. -start нужен при смене начального смещения.
        piece = piece.with_suffix(f".{start}")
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


def ensure_file(root, source):
    path = (root / source["path"]).resolve()
    size, digest = source["size"], source["sha256"]
    if not path.is_relative_to(root) or size <= 0 or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Проверьте относительный путь к файлу, размер и SHA-256 в конфиге")
    path.parent.mkdir(parents=True, exist_ok=True)
    with locked(path.with_suffix(".download.lock")):
        if matches(path, size, digest):
            print(f"{path.name}: локальный файл проверен", file=sys.stderr, flush=True)
            return path

        partial = path.with_suffix(f".{digest[:16]}.part")
        if partial.exists() and partial.stat().st_size > size:
            partial.unlink()
        offset = partial.stat().st_size if partial.exists() else 0
        show_progress(path, offset, size)
        download_file(source["url"], partial, size)
        valid = matches(partial, size, digest)
        if not valid and offset:
            print(f"{path.name}: неверный SHA-256, повтор с начала", file=sys.stderr, flush=True)
            partial.unlink()
            download_file(source["url"], partial, size)
            valid = matches(partial, size, digest)
        if not valid:
            partial.unlink()
            raise ValueError(f"Размер или SHA-256 скачанного файла отличается от конфига: {path}")
        partial.replace(path)
    return path


def download_dataset(root, config):
    """Подготовить локальные файлы датасета и вернуть путь к отзывам."""
    reviews = ensure_file(root, config["reviews"])
    if "meta" in config:
        ensure_file(root, config["meta"])
    return reviews


if __name__ == "__main__":
    for config_path in config_paths("Проверить и при необходимости скачать файлы датасета"):
        root, config = read_config(config_path)
        print(download_dataset(root, config))
