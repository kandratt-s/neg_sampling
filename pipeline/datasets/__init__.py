"""Зарегистрированные датасеты пайплайна."""

from collections.abc import Iterable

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


def select_datasets(datasets: Iterable[Dataset] | Dataset) -> tuple[Dataset, ...]:
    """Проверить все датасеты до загрузки первого исходника."""
    selected = (datasets,) if isinstance(datasets, Dataset) else tuple(datasets)
    if not selected:
        raise ValueError("Выберите хотя бы один датасет")
    if len({d.name for d in selected}) != len(selected):
        raise ValueError("Имена датасетов не должны повторяться")
    for dataset in selected:
        dataset.split_boundaries()
        dataset.rating_threshold()
    return selected
