"""Сохранение рецепта в TOML датасета с сохранением форматирования."""

import fcntl
import os
import tomllib
from collections.abc import Mapping
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path
from stat import S_IMODE
from typing import Any

import tomlkit
from tomlkit.toml_document import TOMLDocument

from pipeline.train import training_params

from .configs import (
    EPOCH, DatasetRef, cutoff_ms, load_dataset, parse_dataset, rating_threshold, split_boundaries,
)
from .files import atomic_path


def _same_setting(left: object, right: object) -> bool:
    """Сравнить значение и тип. В TOML 1, 1.0 и true различаются."""
    return type(left) is type(right) and left == right


def _patch(
    document: TOMLDocument, section: tuple[str, ...], values: Mapping[str, Any],
) -> dict[str, tuple[Any, Any]]:
    """Обновить секцию TOML и вернуть прежние и новые значения изменённых полей."""
    target = document
    for key in section:
        if key not in target:
            target[key] = tomlkit.inline_table() if isinstance(target, tomlkit.items.InlineTable) else tomlkit.table()
        target = target[key]
        if not isinstance(target, dict):
            raise ValueError(f"{'.'.join(section)} должна быть таблицей TOML")
    previous = target.unwrap()
    changes = {}
    for key, value in values.items():
        if not _same_setting(previous.get(key), value):
            changes[".".join((*section, key))] = (previous.get(key), value)
            target[key] = value
    return changes


def _commit(path: Path, original: bytes, edited: bytes) -> None:
    """Проверить снимок конфига перед атомарной заменой."""
    with atomic_path(path) as new:
        with new.open("wb") as stream:
            stream.write(edited)
            os.fchmod(stream.fileno(), S_IMODE(path.stat().st_mode))
            stream.flush()
            os.fsync(stream.fileno())
        if path.read_bytes() != original:
            raise RuntimeError(f"Конфиг изменился во время сохранения: {path}")


def save_defaults(
    dataset: DatasetRef, model: str, *, validation_start: int, test_start: int,
    min_rating: int | float, training: dict[str, Any],
) -> dict[Path, dict[str, tuple[Any, Any]]]:
    """Атомарно сохранить границы, порог и параметры модели в TOML датасета.

    Сохранить форматирование файла и вернуть пары прежних и новых значений по изменённым полям.
    При совпадении настроек вернуть пустой словарь.
    """
    selected = load_dataset(dataset)
    path = selected.path
    boundaries = split_boundaries({}, validation_start=validation_start, test_start=test_start)
    threshold = rating_threshold({}, min_rating)

    with ExitStack() as lock:
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        lock.callback(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_EX)
        original = path.read_bytes()
        document = tomlkit.parse(original.decode())
        current = parse_dataset(path, document.unwrap())
        source_keys = ("root", "reviews", "meta")
        if any(current.options.get(key) != selected.options.get(key) for key in source_keys):
            raise ValueError(f"Исходники в {path} изменились после подготовки выбранного рецепта")
        training_params(model, current, training)

        preparation = {"min_rating": threshold}
        for name, value in zip(("validation_start", "test_start"), boundaries):
            try:
                unchanged = cutoff_ms(current.options, name) == value
            except ValueError:
                unchanged = False
            if not unchanged:
                try:
                    preparation[name] = EPOCH + timedelta(milliseconds=value)
                except OverflowError:
                    preparation[name] = value
        changes = _patch(document, ("preparation",), preparation)
        if training or current.training_for(model):
            changes.update(_patch(document, ("training", model), training))
        edited = tomlkit.dumps(document).encode()
        saved = parse_dataset(path, tomllib.loads(edited.decode()))
        if split_boundaries(saved.options) != boundaries or rating_threshold(saved.options) != threshold:
            raise ValueError(f"{path}: сохранённые значения не воспроизводят параметры подготовки")
        saved_training = saved.training_for(model)
        if saved_training.keys() != training.keys() or any(
            not _same_setting(saved_training[key], value) for key, value in training.items()
        ):
            raise ValueError(f"{path}: текущие параметры обучения несовместимы с выбранным рецептом")
        if changes:
            _commit(path, original, edited)
    return {path: changes} if changes else {}
