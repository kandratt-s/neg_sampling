"""Сохранение рецепта в паре TOML с сохранением форматирования."""

import math
import os
import tempfile
import tomllib
from contextlib import ExitStack
from pathlib import Path
from stat import S_IMODE

from .configs import config_locks, cutoff_ms, cutoff_toml, parse_dataset, parse_model, rating_threshold, split_boundaries
from .results import ExperimentRecipe, ModelInput, Split, TrainingRun


def _selected_recipe(selection):
    if isinstance(selection, ExperimentRecipe):
        return selection
    prepared = selection.prepared if isinstance(selection, TrainingRun) else selection
    if not isinstance(prepared, ModelInput):
        raise TypeError("Ожидается результат подготовки, тренировки или явный ExperimentRecipe")
    if not isinstance(prepared.source, Split) or not prepared.source.from_dataset:
        raise ValueError(
            "Происхождение данных неизвестно. Для воспроизведения укажите в явном рецепте "
            "TOML датасета с исходниками и обе границы, дающие тот же обучающий корпус."
        )
    return selection.recipe


def _same_value(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same_value(left[key], right[key]) for key in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(_same_value(a, b) for a, b in zip(left, right))
    if isinstance(left, float) and math.isnan(left):
        return math.isnan(right)
    return left == right


def _table(document, path, tomlkit):
    for key in path:
        if key not in document:
            table = tomlkit.inline_table() if isinstance(document, tomlkit.items.InlineTable) else tomlkit.table()
            document[key] = table
        document = document[key]
        if not isinstance(document, dict):
            raise ValueError(f"{'.'.join(path)} должна быть таблицей TOML")
    return document


def _set(table, key, value):
    if key in table and isinstance(table[key], dict) and isinstance(value, dict):
        # Сохранить оформление и комментарии у вложенных параметров, которые остаются.
        nested = table[key]
        for old_key in list(nested):
            if old_key not in value:
                del nested[old_key]
        for child, child_value in value.items():
            _set(nested, child, child_value)
    else:
        table[key] = value


def _patch(document, parsed, section, values, tomlkit):
    previous = parsed
    for part in section:
        previous = previous.get(part, {})
        if not isinstance(previous, dict):
            raise ValueError(f"{'.'.join(section)} должна быть таблицей TOML")
    updates = {key: (previous.get(key), value) for key, value in values.items()
               if key not in previous or not _same_value(previous[key], value)}
    if updates:
        target = _table(document, section, tomlkit)
        for key, (_, value) in updates.items():
            _set(target, key, value)
    return {".".join((*section, key)): change for key, change in updates.items()}


def _commit(drafts):
    """Подготовить новые файлы и резервные копии до первой замены."""
    with ExitStack() as stack:
        staged = {}
        for path, (original, edited) in drafts.items():
            work = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=path.parent, prefix=".defaults-")))
            new, backup = work / "new", work / "original"
            mode = S_IMODE(path.stat().st_mode)
            for target, data in ((new, edited), (backup, original)):
                with target.open("wb") as stream:
                    stream.write(data)
                    os.fchmod(stream.fileno(), mode)
                    stream.flush()
                    os.fsync(stream.fileno())
            staged[path] = (new, backup)

        for path, (original, _) in drafts.items():
            if path.read_bytes() != original:
                raise RuntimeError(f"Конфиг изменился во время сохранения: {path}")

        replaced = []
        try:
            for path, (new, backup) in staged.items():
                new.replace(path)
                replaced.append((path, backup))
        except BaseException:
            for path, backup in reversed(replaced):
                backup.replace(path)
            raise


def save_defaults(selection):
    """Сохранить выбранный рецепт и вернуть изменения {путь: {ключ: (было, стало)}}."""
    import tomlkit

    recipe = _selected_recipe(selection)
    boundaries = split_boundaries({}, validation_start=recipe.validation_start, test_start=recipe.test_start)
    threshold = rating_threshold({}, recipe.min_rating)
    dataset_path, model_path = recipe.dataset.path, recipe.model_config
    if dataset_path == model_path:
        raise ValueError("Нужны отдельные TOML датасета и модели")

    with config_locks((dataset_path, model_path), exclusive=True):
        originals = {path: path.read_bytes() for path in (dataset_path, model_path)}
        parsed = {path: tomllib.loads(original.decode()) for path, original in originals.items()}
        documents = {path: tomlkit.parse(original.decode()) for path, original in originals.items()}
        dataset = parse_dataset(dataset_path, parsed[dataset_path])
        source_keys = ("root", "reviews", "meta")
        if any(dataset.options.get(key) != recipe.dataset.options.get(key) for key in source_keys):
            raise ValueError(f"Исходники в {dataset_path} изменились после подготовки выбранного рецепта")
        if parse_model(model_path, parsed[model_path]).name != recipe.model:
            raise ValueError(f"{model_path}: модель конфига изменилась после подготовки рецепта")

        preparation = {"min_rating": threshold}
        for name, value in zip(("validation_start", "test_start"), boundaries):
            try:
                unchanged = cutoff_ms(dataset.options, name) == value
            except ValueError:
                unchanged = False
            if not unchanged:
                preparation[name] = cutoff_toml(value)
        changes = {
            dataset_path: _patch(documents[dataset_path], parsed[dataset_path],
                                 ("preparation",), preparation, tomlkit),
            model_path: _patch(documents[model_path], parsed[model_path],
                               ("datasets", dataset.name, "training"), recipe.training, tomlkit),
        }
        changed = {path: updates for path, updates in changes.items() if updates}
        drafts = {path: (originals[path], tomlkit.dumps(documents[path]).encode()) for path in changed}
        resulting = {path: tomllib.loads(drafts[path][1].decode()) if path in drafts else values
                     for path, values in parsed.items()}
        saved_dataset = resulting[dataset_path]
        if split_boundaries(saved_dataset) != boundaries or rating_threshold(saved_dataset) != threshold:
            raise ValueError(f"{dataset_path}: сохранённые значения не воспроизводят параметры подготовки")
        saved_model = parse_model(model_path, resulting[model_path]).training_for(dataset.name)
        if not _same_value(saved_model, recipe.training):
            raise ValueError(f"{model_path}: текущие дефолты обучения несовместимы с выбранным рецептом")
        _commit(drafts)
    return changed
