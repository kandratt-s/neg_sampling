"""Подготовить данные для Popularity, Item-KNN и implicit ALS: python -m pipeline.transform."""
import hashlib
import json
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import scipy
from scipy.sparse import csr_matrix, save_npz

if __package__:
    from .common import config_paths, locked, matches, read_config, sha256
else:  # Прямой запуск: python pipeline/transform.py
    from common import config_paths, locked, matches, read_config, sha256


EVENT_COLUMNS = {
    "user_id": pl.String,
    "parent_asin": pl.String,
    "timestamp": pl.Int64,
    "rating": pl.Float64,
}
EVENTS_VERSION = 1  # Повышаем при изменении правил подготовки events.parquet.
SPLIT_VERSION = 1  # Повышаем при изменении правил разбиения.
SPLIT_FILES = ("users.parquet", "items.parquet", "train.parquet", "validation.parquet", "test.parquet")
MODEL_FILES = {
    "als": "user_items.npz",
    "item_knn": "item_users.npz",
    "popularity": "item_counts.npy",
}


def load_cached(folder, recipe, outputs):
    try:
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest["recipe"] != recipe or set(manifest["files"]) != set(outputs):
            return False
        for name, info in manifest["files"].items():
            if not matches(folder / name, info["size"], info["sha256"]):
                return False
        return True
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return False


def stage_key(recipe):
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()


def materialize(parent, recipe, outputs, build):
    """Вернуть проверенный результат или собрать его в соседнем временном каталоге."""
    key = stage_key(recipe)
    folder = parent / key
    parent.mkdir(parents=True, exist_ok=True)
    with locked(parent / f"{key}.lock"):
        if load_cached(folder, recipe, outputs):
            return folder
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            work = Path(tmp) / "new"
            work.mkdir()
            stats = build(work)
            files = {name: {"size": (work / name).stat().st_size, "sha256": sha256(work / name)}
                     for name in outputs}
            (work / "manifest.json").write_text(json.dumps(
                {"recipe": recipe, "stats": stats, "files": files}, indent=2, ensure_ascii=False))
            if folder.exists():
                folder.rename(Path(tmp) / "damaged")
            work.rename(folder)
    return folder


def write_events(raw, work):
    events = work / "events.parquet"
    (
        pl.scan_ndjson(raw, schema=EVENT_COLUMNS)
        .filter(
            pl.col("user_id") != "",
            pl.col("parent_asin") != "",
            pl.col("timestamp").is_not_null(),
            pl.col("rating").is_between(1, 5),
        )
        .rename({"parent_asin": "item_id", "timestamp": "timestamp_ms"})
        .sink_parquet(events, engine="streaming")
    )
    count = pl.scan_parquet(events).select(pl.len()).collect().item()
    if not count:
        raise ValueError("Нет валидных событий")
    return {"events": count}


def write_ids(train, work, entity):
    column = f"{entity}_id"
    index = f"{entity}_idx"
    path = work / f"{entity}s.parquet"
    (
        train.select(column)
        .unique()
        .sort(column)
        .with_row_index(index)
        .select(column, pl.col(index).cast(pl.Int32))
        .sink_parquet(path, engine="streaming")
    )
    return pl.scan_parquet(path)


def index_pairs(pairs, users, items):
    return pairs.join(users, on="user_id").join(items, on="item_id")


def write_split(event_path, work, rules):
    events = pl.scan_parquet(event_path)
    valid = int(rules["validation_start"].timestamp() * 1000)
    test = int(rules["test_start"].timestamp() * 1000)
    threshold = rules["min_rating"]
    timestamp = pl.col("timestamp_ms")
    train = events.filter(timestamp < valid)
    users = write_ids(train, work, "user")
    items = write_ids(train, work, "item")

    keys = ["user_idx", "item_idx"]
    train_path = work / "train.parquet"
    # Сначала пишем числовые пары, чтобы соединения и группировка выполнялись по очереди.
    with tempfile.TemporaryDirectory(dir=work) as temporary:
        indexed_path = Path(temporary) / "train_rows.parquet"
        (
            index_pairs(train, users, items)
            .select(*keys, (pl.col("rating") >= threshold).alias("positive"))
            .sink_parquet(indexed_path, engine="streaming")
        )
        (
            pl.scan_parquet(indexed_path)
            .group_by(keys)
            .agg(pl.col("positive").any())
            .sink_parquet(train_path, engine="streaming")
        )

    seen = pl.scan_parquet(train_path).select(keys)
    coverage = {}
    for part, period in (
        ("validation", (timestamp >= valid) & (timestamp < test)),
        ("test", timestamp >= test),
    ):
        targets = (
            events.filter(period, pl.col("rating") >= threshold)
            .select("user_id", "item_id")
            .unique()
        )
        out = work / f"{part}.parquet"
        (
            index_pairs(targets, users, items)
            .select(keys)
            .join(seen, on=keys, how="anti")
            .sink_parquet(out, engine="streaming")
        )
        coverage[part] = {
            "positive_pairs": targets.select(pl.len()).collect(engine="streaming").item(),
            "eligible_pairs": pl.scan_parquet(out).select(pl.len()).collect().item(),
        }
    return coverage


def write_model_inputs(work, models):
    rows = pl.read_parquet(work / "train.parquet")
    users, items, positive = (rows[name].to_numpy() for name in ("user_idx", "item_idx", "positive"))
    if not positive.any():
        raise ValueError("В train нет положительных пар. Проверьте даты и порог.")
    shape = (int(users.max()) + 1, int(items.max()) + 1)
    seen = csr_matrix((np.ones(users.size, dtype=bool), (users, items)), shape=shape)
    save_npz(work / "seen_user_items.npz", seen, compressed=False)
    del seen

    positive_items = items[positive]
    if "als" in models or "item_knn" in models:
        positive_users = users[positive]
        weights = np.ones(positive_items.size, dtype=np.float32)
        user_items = None
        if "als" in models:
            user_items = csr_matrix((weights, (positive_users, positive_items)), shape=shape)
            save_npz(work / MODEL_FILES["als"], user_items, compressed=False)
        if "item_knn" in models:
            item_users = user_items.T.tocsr() if user_items is not None else csr_matrix(
                (weights, (positive_items, positive_users)), shape=shape[::-1],
            )
            save_npz(work / MODEL_FILES["item_knn"], item_users, compressed=False)
    if "popularity" in models:
        counts = np.bincount(positive_items, minlength=shape[1]).astype(np.int32)
        np.save(work / MODEL_FILES["popularity"], counts)
    return {"users": shape[0], "items": shape[1], "seen_pairs": users.size,
            "positive_pairs": positive_items.size}


def prepare_data(root, config, raw, models=None):
    models = sorted(set(MODEL_FILES if models is None else models))
    if not models or set(models) - MODEL_FILES.keys():
        raise ValueError(f"Выберите модели из {', '.join(MODEL_FILES)}")
    source, rules = config["reviews"], config["preparation"]
    dates = [rules[key] for key in ("validation_start", "test_start")]
    if any(not isinstance(d, datetime) or d.utcoffset() is None for d in dates):
        raise ValueError("Границы разбиения должны содержать часовой пояс")
    if dates[0] >= dates[1] or not 1 <= rules["min_rating"] <= 5:
        raise ValueError("Нужны validation_start < test_start и min_rating от 1 до 5")

    events_recipe = {"source": source, "events_version": EVENTS_VERSION, "polars": pl.__version__}
    events = root / "processed" / stage_key(events_recipe)
    split_recipe = {
        "events": str(events.relative_to(root) / "events.parquet"),
        "split_version": SPLIT_VERSION,
        "min_rating": rules["min_rating"],
        "validation_start": dates[0].isoformat(),
        "test_start": dates[1].isoformat(),
        "polars": pl.__version__,
    }
    split_parent = root / "splits"
    split_dir = split_parent / stage_key(split_recipe)
    recipe = {
        **split_recipe,
        "source": source,
        "split": str(split_dir.relative_to(root)),
        "models": models,
        "transform_sha256": sha256(Path(__file__)),
        "versions": {"polars": pl.__version__, "numpy": np.__version__, "scipy": scipy.__version__},
        "train": "До validation_start; положительная пара, если хотя бы один rating >= min_rating.",
        "ids": "По всем отзывам train; индексы с нуля в лексикографическом порядке.",
        "holdout": "Validation [validation_start, test_start), test [test_start, +inf). "
                   "Уникальные положительные пары известных ID за вычетом просмотренных в train.",
        "matrices": "user_items и item_users: бинарные положительные пары train в CSR; "
                    "seen_user_items: все просмотренные пары; item_counts: число положительных пользователей.",
    }
    outputs = (*SPLIT_FILES, "seen_user_items.npz", *(MODEL_FILES[name] for name in models))

    def build_events(work):
        if not raw.is_file():
            raise FileNotFoundError(f"Файл отзывов отсутствует: {raw}. Сначала запустите pipeline.download.")
        if not matches(raw, source["size"], source["sha256"]):
            raise ValueError(f"Файл отзывов не совпадает с конфигом: {raw}")
        return write_events(raw, work)

    def build_split(work):
        materialize(root / "processed", events_recipe, ("events.parquet",), build_events)
        return {"coverage": write_split(events / "events.parquet", work, rules)}

    def build(work):
        materialize(split_parent, split_recipe, SPLIT_FILES, build_split)
        with locked(split_dir.with_suffix(".lock")):
            for name in SPLIT_FILES:
                # Один набор Parquet на диске для всех наборов моделей.
                (work / name).hardlink_to(split_dir / name)
            split_stats = json.loads((split_dir / "manifest.json").read_text())["stats"]
        return {**write_model_inputs(work, models), **split_stats}

    return materialize(root / "prepared", recipe, outputs, build)


def prepare(config_path):
    root, config = read_config(config_path)
    raw = (root / config["reviews"]["path"]).resolve()
    if not raw.is_relative_to(root):
        raise ValueError("Файл отзывов должен лежать в каталоге датасета")
    return prepare_data(root, config, raw)


if __name__ == "__main__":
    for config_path in config_paths("Подготовить данные для обучения"):
        print(prepare(config_path))
