"""Преобразование JSONL отзывов в четыре столбца событий."""

from pathlib import Path

import polars as pl


def transform(raw: Path) -> pl.DataFrame:
    """Отобрать валидные отзывы. Разбиение запишет их сразу в три Parquet."""
    schema = {"user_id": pl.String, "parent_asin": pl.String, "rating": pl.Float64, "timestamp": pl.Int64}
    return (
        pl.scan_ndjson(raw, schema=schema)
        .filter(
            pl.col("user_id") != "",
            pl.col("parent_asin") != "",
            pl.col("timestamp").is_not_null(),
            pl.col("rating").is_between(1, 5),
        )
        .rename({"parent_asin": "item_id"})
        .with_columns(pl.col("user_id", "item_id").cast(pl.Categorical))
        .collect(engine="streaming")
    )
