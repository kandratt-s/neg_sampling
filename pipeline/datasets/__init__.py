"""Зарегистрированные датасеты пайплайна."""

from .amazon import BeautyDataset, BooksDataset, ToysDataset
from .base import Dataset, DatasetInterface, SourceFile


DATASETS = {"beauty": BeautyDataset, "books": BooksDataset, "toys": ToysDataset}
DatasetRef = Dataset | str


def get_dataset(dataset: DatasetRef) -> Dataset:
    """Получить датасет по имени или использовать переданный экземпляр."""
    if isinstance(dataset, Dataset):
        return dataset
    if dataset not in DATASETS:
        raise ValueError(f"Неизвестный датасет {dataset!r}. Доступны: {', '.join(DATASETS)}")
    return DATASETS[dataset]()
