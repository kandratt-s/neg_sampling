"""Преобразование JSONL отзывов в четыре столбца событий."""

from pathlib import Path

import polars as pl
from tqdm import tqdm


def transform(raw: Path, *, progress: bool = False) -> pl.DataFrame:
    """Отобрать валидные отзывы. Разбиение запишет их сразу в три Parquet."""
    schema = {"user_id": pl.String, "parent_asin": pl.String, "rating": pl.Float64, "timestamp": pl.Int64}
    events = (
        pl.scan_ndjson(raw, schema=schema)
        .filter(
            pl.col("user_id") != "",
            pl.col("parent_asin") != "",
            pl.col("timestamp").is_not_null(),
            pl.col("rating").is_between(1, 5),
        )
        .rename({"parent_asin": "item_id"})
        .with_columns(pl.col("user_id", "item_id").cast(pl.Categorical))
    )
    if not progress:
        return events.collect(engine="streaming")

    # Число валидных строк заранее неизвестно. Второй проход по JSONL не нужен.
    batches = []
    with tqdm(desc=f"{raw.name} · чтение JSONL", unit=" отзывов", mininterval=1) as bar:
        for batch in events.collect_batches(engine="streaming"):
            batches.append(batch)
            bar.update(batch.height)
    return pl.concat(batches, rechunk=False) if batches else pl.DataFrame(schema=events.collect_schema())
