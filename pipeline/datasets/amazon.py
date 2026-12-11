"""Категории датасета Amazon Reviews 2023."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .base import Dataset, SourceFile


AMAZON_ROOT = Path(__file__).resolve().parents[2] / "Amazon-Reviews-2023"
AMAZON_REVISION = "2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e"
AMAZON_URL = f"https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/{AMAZON_REVISION}"


def amazon_file(path: str, size: int, sha256: str) -> SourceFile:
    return SourceFile(path, f"{AMAZON_URL}/{path}", size, sha256)


@dataclass(frozen=True, kw_only=True)
class AmazonReviewsDataset(Dataset):
    root: Path = AMAZON_ROOT
    core_n: int = 4


@dataclass(frozen=True, kw_only=True)
class BooksDataset(AmazonReviewsDataset):
    name: str = "books"
    reviews: SourceFile = amazon_file(
        "raw/review_categories/Books.jsonl", 20121186727,
        "14f524701f3e6e850d938e09961675c397078eb7af06a99892af8fab811d5a0d",
    )
    meta: SourceFile = amazon_file(
        "raw/meta_categories/meta_Books.jsonl", 14697581022,
        "3b008960580e390874b6723d438a3df3558bc98b9547ed37c90dc1659109cec7",
    )
    validation_start: datetime = datetime.fromisoformat("2023-08-17T02:12:29.017Z")
    test_start: datetime = datetime.fromisoformat("2023-08-31T02:12:29.017Z")


@dataclass(frozen=True, kw_only=True)
class BeautyDataset(AmazonReviewsDataset):
    name: str = "beauty"
    reviews: SourceFile = amazon_file(
        "raw/review_categories/Beauty_and_Personal_Care.jsonl", 11021458876,
        "24f139d51014f50c052b69bdf5ca95e2e2656e80aabda2da3fdad29bb1931a53",
    )
    meta: SourceFile = amazon_file(
        "raw/meta_categories/meta_Beauty_and_Personal_Care.jsonl", 2835194976,
        "c8a69eba6579f1a3a2b6d6d564846f3c59839d0c859ff180a63a97a245c3bec2",
    )
    validation_start: datetime = datetime.fromisoformat("2023-08-16T16:30:23.621Z")
    test_start: datetime = datetime.fromisoformat("2023-08-30T16:30:23.621Z")


@dataclass(frozen=True, kw_only=True)
class ToysDataset(AmazonReviewsDataset):
    name: str = "toys"
    reviews: SourceFile = amazon_file(
        "raw/review_categories/Toys_and_Games.jsonl", 7316094780,
        "2e6157468ea97963098fe6b14749eda8d16a4443e718dcf6cbd0726c781fd938",
    )
    meta: SourceFile = amazon_file(
        "raw/meta_categories/meta_Toys_and_Games.jsonl", 2637909430,
        "caca4bc34518426d45e2924d1042923d9d3cd89eb69f4daeb0b3a9c87e278a9a",
    )
    validation_start: datetime = datetime.fromisoformat("2023-08-16T02:18:35.517Z")
    test_start: datetime = datetime.fromisoformat("2023-08-30T02:18:35.517Z")
