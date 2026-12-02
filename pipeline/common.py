"""Общие функции для конфигов и локальных файлов."""
import argparse
import fcntl
import hashlib
import tomllib
from contextlib import contextmanager
from pathlib import Path


def config_paths(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("configs", type=Path, nargs="*", help="По умолчанию: все configs/datasets/*.toml")
    default_dir = Path(__file__).resolve().parents[1] / "configs/datasets"
    paths = parser.parse_args().configs or sorted(default_dir.glob("*.toml"))
    if not paths:
        parser.error("Конфиги датасетов не найдены")
    return paths


def read_config(path):
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    return (path.parent / config["root"]).resolve(), config


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def locked(path):
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def matches(path, size, digest):
    return path.is_file() and path.stat().st_size == size and sha256(path) == digest
