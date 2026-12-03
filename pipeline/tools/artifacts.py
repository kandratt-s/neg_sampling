"""Версии входов, кэш этапов и публикация артефактов."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

from .files import file_signature, locked, read_json, sha256, write_json


def update_link(link, target):
    link.parent.mkdir(parents=True, exist_ok=True)
    relative = Path(os.path.relpath(target, link.parent))
    if link.is_symlink() and link.readlink() == relative:
        return
    if link.exists() and not link.is_symlink():
        raise FileExistsError(f"Путь для ссылки занят: {link}")
    with tempfile.TemporaryDirectory(dir=link.parent) as temp:
        new_link = Path(temp) / "link"
        new_link.symlink_to(relative, target_is_directory=True)
        new_link.replace(link)


def latest(parent, dataset):
    return parent / "by-dataset" / dataset


def input_version(path, producer):
    """Зафиксировать вход. У артефакта с действующей подписью брать версию из его манифеста."""
    path = path.resolve()
    signature = file_signature(path)
    if signature is None:
        raise FileNotFoundError(f"Нет входного файла: {path}. Сначала запустите pipeline.{producer}.")
    if producer != "download":
        files = read_json(path.parent / "manifest.json").get("files")
        record = files.get(path.name) if isinstance(files, dict) else None
        if isinstance(record, dict) and record.get("local") == signature:
            digest = record.get("sha256")
            if isinstance(digest, str) and len(digest) == 64:
                return path, signature, {"sha256": digest}
    return path, signature, {"path": str(path), "local": signature}


def load_cached(folder, recipe, outputs):
    manifest = read_json(folder / "manifest.json")
    files = manifest.get("files")
    if manifest.get("recipe") != recipe or not isinstance(files, dict) or set(files) != set(outputs):
        return False
    for name in outputs:
        record = files[name]
        signature = file_signature(folder / name)
        if (not isinstance(record, dict) or signature is None or record.get("local") != signature
                or not isinstance(record.get("sha256"), str) or len(record["sha256"]) != 64):
            return False
    return True


def _check_inputs(inputs, when):
    for path, signature in inputs.items():
        if file_signature(path) != signature:
            raise RuntimeError(f"Вход изменился {when} подготовки: {path}")


def materialize(parent, dataset, recipe, outputs, build, inputs, *, publish=True, label=None):
    """Сохранить версию комплекта и при необходимости переключить ссылку CLI."""
    name = f"{label or parent.name}/{dataset}"
    key = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    versions = parent / "versions" / dataset / key
    versions.mkdir(parents=True, exist_ok=True)
    with locked(versions.parent / ".lock"):
        _check_inputs(inputs, "до начала")
        pointer = versions / "current"
        folder = pointer.resolve()
        if load_cached(folder, recipe, outputs):
            action = "пропуск"
        else:
            with tempfile.TemporaryDirectory(dir=versions, prefix=".tmp-") as temp:
                work = Path(temp) / "result"
                work.mkdir()
                build(work)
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
