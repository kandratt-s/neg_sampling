import json
import os
import runpy
import sys
import tempfile
import unittest
from collections import Counter
from collections.abc import Iterable
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from datetime import datetime
from io import BytesIO, StringIO
from itertools import islice
from pathlib import Path
from threading import Barrier, Event
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request
from unittest.mock import patch

import numpy as np
import polars as pl

import main
from pipeline import download, evaluate, split, train, transform
from pipeline.models import MODELS
from pipeline.tools.progress import Progress
from pipeline.tools import files as file_tools, model_inputs
from pipeline.datasets import Dataset, SourceFile, get_dataset


ReviewRow = tuple[str, str | None, int | float, int | None]

PROJECT = Path(__file__).resolve().parents[1]
CUTOFF = 1672531200000
VALIDATION = CUTOFF - 2
SCHEMA = {"user_id": pl.String, "item_id": pl.String, "rating": pl.Float64, "timestamp": pl.Int64}
TRAIN = [("a", "x", 4, VALIDATION - 1), ("a", "x", 4, VALIDATION - 1),
         ("a", "y", 1, VALIDATION - 1), ("b", "x", 5, VALIDATION - 2), ("b", "z", 2, VALIDATION - 2)]
TEST = [("cold-user", "cold-item", 1, CUTOFF), ("b", "x", 5, CUTOFF + 1)]
INVALID = [("", "y", 4, CUTOFF), ("a", None, 4, CUTOFF), ("b", "", 4, CUTOFF),
           ("a", "y", 0, CUTOFF), ("a", "y", 6, CUTOFF), ("a", "y", 4, None)]


def payload(rows: Iterable[ReviewRow]) -> bytes:
    return "".join(json.dumps(dict(user_id=u, parent_asin=i, asin="variant", rating=r, timestamp=t))
                   + "\n" for u, i, r, t in rows).encode()


def source_file(source: Path, path: str) -> SourceFile:
    return SourceFile(path, source.as_uri(), source.stat().st_size, file_tools.sha256(source))


def fixture_dataset(name: str, root: Path, **options) -> Dataset:
    params = {"validation_start": VALIDATION, "test_start": CUTOFF} | options
    return Dataset(name=name, root=root, **params)


def replace_same_size(path: Path, data: bytes) -> None:
    """Изменить содержимое файла, сохранив его размер и время модификации."""
    before = path.stat()
    if len(data) != before.st_size:
        raise ValueError("Размер данных должен совпадать")
    path.write_bytes(data)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


class PipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = self.base / "data"
        self.origin = self.base / "reviews.jsonl"
        self.origin.write_bytes(payload(TRAIN + TEST + INVALID))
        self.meta = self.base / "meta.jsonl"
        self.meta.write_text('{"parent_asin": "x"}\n')
        self.reviews = source_file(self.origin, "raw/review_categories/books.jsonl")
        self.metadata = source_file(self.meta, "raw/meta_categories/meta_books.jsonl")
        self.dataset = fixture_dataset("books", self.root, reviews=self.reviews, meta=self.metadata)
        self.raw = self.root / self.reviews.path
        self.journal = self.root / "raw/verified.json"
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(redirect_stderr(StringIO()))

    def test_progress_and_silent_runs_produce_the_same_results(self):
        self.origin.write_bytes(payload(TRAIN + [("a", "z", 5, VALIDATION)] + TEST + INVALID))
        dataset = replace(self.dataset, reviews=source_file(self.origin, self.reviews.path))
        with redirect_stderr(StringIO()) as quiet:
            expected = main.run_pipeline(dataset, ["item_knn"])["books"]["item_knn"]
        self.assertEqual(quiet.getvalue(), "")
        with redirect_stderr(StringIO()) as stream:
            actual = main.run_pipeline(dataset, ["item_knn"], progress=True)["books"]["item_knn"]
        self.assertTrue(expected.users.equals(actual.users))
        self.assertEqual(expected.data["metrics"], actual.data["metrics"])
        log = stream.getvalue()
        previous = -1
        for message in ("локальный файл", "чтение JSONL", "8 валидных отзывов",
                        "train.parquet · записано 5", "validation.parquet · записано 1",
                        "test.parquet · записано 2", "books/validation · [1/4]", "Вариант 1/3",
                        "books/test · [4/4]", "Запись item_knn.npz", "Результаты сохранены"):
            position = log.index(message)
            self.assertGreater(position, previous)
            previous = position

    def test_progress_with_no_valid_rows_preserves_schema(self):
        self.origin.write_bytes(payload(INVALID))
        self.assertTrue(transform.transform(self.origin, progress=True).equals(transform.transform(self.origin)))

    def test_long_step_reports_elapsed_time_and_propagates_errors(self):
        updated = Event()

        def capture(message, **kwargs):
            if "прошло" in message:
                updated.set()

        with (patch("pipeline.tools.progress.UPDATE_SECONDS", 0.01),
              patch("pipeline.tools.progress.tqdm.write", side_effect=capture),
              self.assertRaisesRegex(RuntimeError, "сбой")):
            with Progress("books", True).step("Подготовка"):
                self.assertTrue(updated.wait(timeout=2))
                raise RuntimeError("сбой")

    def test_no_sidecars_or_download_for_existing_reviews(self):
        self.raw.parent.mkdir(parents=True)
        self.raw.write_bytes(self.origin.read_bytes())
        before = file_tools.file_signature(self.raw)
        with patch.object(download, "urlopen", side_effect=AssertionError):
            self.assertEqual(download.download(self.dataset), self.raw)
        self.assertEqual(file_tools.file_signature(self.raw), before)
        self.assertEqual([p for p in self.root.rglob("*") if p.is_file()], [self.raw])

    def test_existing_verified_reviews_need_no_rescan_but_corruption_is_detected(self):
        download.download(self.dataset)
        entry = {"size": self.reviews.size, "sha256": self.reviews.sha256,
                 "local": file_tools.file_signature(self.raw)}
        self.journal.write_text(json.dumps({"version": 1, "files": {self.reviews.path: entry}}))
        with patch.object(download, "sha256", side_effect=AssertionError):
            download.download(self.dataset)
        replace_same_size(self.raw, b"!" * self.reviews.size)
        download.download(self.dataset)
        self.assertEqual(self.raw.read_bytes(), self.origin.read_bytes())

    def test_download_confines_files_to_raw(self) -> None:
        for path in ("outside.jsonl", "raw/../outside.jsonl", str(self.raw), "raw/verified.json"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "внутри raw"):
                download.ensure_file(self.root, replace(self.reviews, path=path))
        self.root.mkdir()
        (self.root / "raw").symlink_to(self.base)
        with self.assertRaisesRegex(ValueError, "Символьная ссылка"):
            download.ensure_file(self.root, self.reviews)

    def test_wrong_digest_never_published(self) -> None:
        source = replace(self.reviews, sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "отличается от описания датасета"):
            download.ensure_file(self.root, source)
        self.assertFalse(self.raw.exists())
        self.assertFalse(self.journal.exists())

    def test_resumes_after_interruption(self) -> None:
        body = self.origin.read_bytes()
        offsets = []

        def serve(request: Request, **kwargs: Any) -> BytesIO:
            start = int(request.get_header("Range").split("=")[1].split("-")[0])
            offsets.append(start)
            end = len(body) - 1
            response = BytesIO(body[:50] if start == 0 else body[start:])
            response.status = 206
            response.headers = {"Content-Range": f"bytes {start}-{end}/{len(body)}"}
            return response

        with patch.object(download, "RETRIES", 1), patch.object(download, "urlopen", side_effect=serve):
            with self.assertRaises(RuntimeError):
                download.ensure_file(self.root, self.reviews)
            self.assertFalse(self.raw.exists())
            download.ensure_file(self.root, self.reviews)
        self.assertEqual(offsets, [0, 50])
        self.assertEqual(self.raw.read_bytes(), body)

    def test_server_ignores_range_and_sends_whole_file(self):
        body = self.origin.read_bytes()
        partial = self.base / "reviews.part"
        partial.write_bytes(body[:50])
        response = BytesIO(body)
        response.status = 200
        with patch.object(download, "urlopen", return_value=response) as request:
            download.download_file(self.reviews.url, partial, len(body))
        request.assert_called_once()
        self.assertEqual(partial.read_bytes(), body)

    def test_wrong_range_is_never_written(self):
        response = BytesIO(self.origin.read_bytes())
        response.status = 206
        response.headers = {"Content-Range": "bytes 5-9/10"}
        with (patch.object(download, "urlopen", return_value=response),
              patch.object(download, "RETRIES", 1), self.assertRaises(RuntimeError)):
            download.ensure_file(self.root, self.reviews)
        self.assertEqual(list(self.raw.parent.iterdir()), [])

    def test_rate_limit_pauses_both_workers_then_resumes_in_order(self):
        body = b"abcdefghijklmnop"
        target = self.base / "test.part"
        target.write_bytes(body[:2])
        initial = Barrier(2, timeout=3)
        requests = []
        delays = []

        def serve(request, **kwargs):
            start, end = map(int, request.get_header("Range").split("=")[1].split("-"))
            requests.append(start)
            if not delays:
                initial.wait()
                delay = "20" if start == 2 else "60"
                raise HTTPError(request.full_url, 429, "Too Many Requests", {"Retry-After": delay}, None)
            response = BytesIO(body[start:end + 1])
            response.status = 206
            response.headers = {"Content-Range": f"bytes {start}-{end}/{len(body)}"}
            return response

        with (patch.object(download, "CHUNK_SIZE", 4), patch.object(download, "urlopen", side_effect=serve),
              patch.object(download.time, "sleep", side_effect=delays.append),
              patch.object(download.random, "uniform", return_value=0.75), redirect_stderr(StringIO()) as log):
            download.download_file("https://huggingface.co/example", target, len(body))
        self.assertCountEqual(requests[:2], [2, 4])
        self.assertEqual(delays, [60.75])
        self.assertEqual(requests[2:], [2, 4, 8, 12])
        self.assertEqual(log.getvalue().count("HTTP 429"), 1)
        self.assertEqual(target.read_bytes(), body)

    def test_rate_limit_accepts_http_date_and_retries_only_failed_part(self):
        body = b"abcdefgh"
        target = self.base / "test.part"
        offsets = []

        def serve(request, **kwargs):
            start, end = map(int, request.get_header("Range").split("=")[1].split("-"))
            offsets.append(start)
            if start == 4 and offsets.count(4) == 1:
                headers = {"Retry-After": "Thu, 01 Jan 1970 00:01:00 GMT"}
                raise HTTPError(request.full_url, 429, "Too Many Requests", headers, None)
            response = BytesIO(body[start:end + 1])
            response.status = 206
            response.headers = {"Content-Range": f"bytes {start}-{end}/{len(body)}"}
            return response

        with (patch.object(download, "CHUNK_SIZE", 4), patch.object(download, "urlopen", side_effect=serve),
              patch.object(download.time, "time", return_value=12), patch.object(download.time, "sleep") as wait,
              patch.object(download.random, "uniform", return_value=1)):
            download.download_file("https://huggingface.co/example", target, len(body))
        wait.assert_called_once_with(49)
        self.assertCountEqual(offsets, [0, 4, 4])
        self.assertEqual(target.read_bytes(), body)

    def test_repeated_rate_limits_back_off_and_stop(self):
        def reject(request, **kwargs):
            raise HTTPError(request.full_url, 429, "Too Many Requests", {"Retry-After": "bad"}, None)

        with (patch.object(download, "RETRIES", 3), patch.object(download, "urlopen", side_effect=reject) as get,
              patch.object(download.time, "sleep") as wait, patch.object(download.random, "uniform", return_value=1),
              self.assertRaisesRegex(RuntimeError, "429")):
            download.ensure_file(self.root, self.reviews)
        self.assertEqual([call.args[0] for call in wait.call_args_list], [31, 61])
        self.assertEqual(get.call_count, 3)
        self.assertFalse(self.raw.exists())

    def test_parallel_ranges_keep_existing_prefix(self) -> None:
        self.raw.parent.mkdir(parents=True)
        source = replace(self.reviews, url="https://huggingface.co/datasets/example/reviews")
        partial = self.raw.with_suffix(f".{source.sha256[:16]}.part")
        body = self.origin.read_bytes()
        partial.write_bytes(body[:150])
        offsets = []

        def serve(request: Request, **kwargs: Any) -> BytesIO:
            start, end = map(int, request.get_header("Range").split("=")[1].split("-"))
            offsets.append(start)
            response = BytesIO(body[start:end + 1])
            response.status = 206
            response.headers = {"Content-Range": f"bytes {start}-{end}/{len(body)}"}
            return response

        with patch.object(download, "CHUNK_SIZE", 128), patch.object(download, "urlopen", side_effect=serve):
            self.assertEqual(download.ensure_file(self.root, source).read_bytes(), body)
        self.assertEqual(min(offsets), 150)
        self.assertTrue(all(offset % 128 == 0 for offset in offsets if offset != 150))
        self.assertFalse(partial.exists())

    def test_main_runs_all_models_and_datasets(self) -> None:
        datasets = [replace(self.dataset, name=name) for name in ("beauty", "books", "toys")]
        with (patch.object(sys, "argv", ["main.py"]),
              patch("pipeline.datasets.BeautyDataset", return_value=datasets[0]),
              patch("pipeline.datasets.BooksDataset", return_value=datasets[1]),
              patch("pipeline.datasets.ToysDataset", return_value=datasets[2])):
            runpy.run_path(str(PROJECT / "main.py"), run_name="__main__")
        for dataset in datasets:
            self.assertEqual({p.name for p in dataset.folder.iterdir()},
                             {"train.parquet", "validation.parquet", "test.parquet",
                              "als.npz", "popularity.npz", "item_knn.npz"})
            for name in MODELS:
                fitted = train.read_model(dataset.folder / f"{name}.npz", dataset)
                self.assertEqual(fitted.metadata["partition"], "test")

    def test_extra_arguments_cannot_start_a_full_run(self) -> None:
        with (patch.object(sys, "argv", ["main.py", "beauty"]),
              patch.object(download, "download", side_effect=AssertionError),
              self.assertRaisesRegex(SystemExit, "без аргументов")):
            runpy.run_path(str(PROJECT / "main.py"), run_name="__main__")

    def test_only_three_parts_and_final_weights_are_written(self):
        validation = [("a", "z", 5, VALIDATION)]
        self.origin.write_bytes(payload(TRAIN + validation + TEST + INVALID))
        dataset = replace(self.dataset, reviews=source_file(self.origin, self.reviews.path))
        with (patch.object(np, "savez", wraps=np.savez) as save,
              patch.object(model_inputs, "training_corpus", wraps=model_inputs.training_corpus) as core,
              patch.object(model_inputs, "build_axes", wraps=model_inputs.build_axes) as axes,
              patch.object(model_inputs, "evaluation_data", wraps=model_inputs.evaluation_data) as targets):
            results = main.run_pipeline(dataset, ks=(1, 2))["books"]
        self.assertEqual([save.call_count, core.call_count, axes.call_count, targets.call_count], [3, 2, 2, 2])
        self.assertEqual(set(results), {"als", "item_knn", "popularity"})
        files = {self.raw} | {self.dataset.folder / filename for filename in (
            "train.parquet", "validation.parquet", "test.parquet", "als.npz", "item_knn.npz", "popularity.npz")}
        self.assertEqual({p for p in self.root.rglob("*") if p.is_file() or p.is_symlink()}, files)
        self.assertEqual({p.name for p in self.root.iterdir()}, {"raw", "artifacts"})
        for part, expected in zip(split.PARTS, (TRAIN, validation, TEST)):
            actual = pl.read_parquet(self.dataset.folder / f"{part}.parquet")
            self.assertEqual(actual.schema, SCHEMA)
            self.assertEqual(Counter(actual.rows()), Counter(expected))
        for report in results.values():
            self.assertEqual(report.data["k"], [1, 2])
            self.assertEqual(report.data["users_evaluated"], 2)

    def test_repeat_only_reuses_raw_and_replaces_the_result_set(self):
        main.run_pipeline(self.dataset)
        with (patch.object(pl, "scan_parquet", side_effect=AssertionError),
              patch.object(np, "load", side_effect=AssertionError),
              patch.object(download, "urlopen", side_effect=AssertionError),
              patch.object(main, "transform", wraps=transform.transform) as convert):
            result = main.run_pipeline(self.dataset, ["popularity", "popularity"])
        convert.assert_called_once()
        self.assertEqual(list(result["books"]), ["popularity"])
        self.assertEqual({p.name for p in self.dataset.folder.iterdir()},
                         {"train.parquet", "test.parquet", "validation.parquet", "popularity.npz"})

    def test_failure_leaves_previous_datasets_untouched(self):
        other = replace(self.dataset, name="other", root=self.base / "other")
        datasets = (self.dataset, other)
        main.run_pipeline(datasets, ["popularity"])
        before = {p: p.stat().st_ino for d in datasets for p in d.folder.iterdir()}
        with (patch.object(main, "evaluate", side_effect=[None, RuntimeError("сбой")]),
              self.assertRaisesRegex(RuntimeError, "сбой")):
            main.run_pipeline(datasets, ["popularity"])
        self.assertEqual({p: p.stat().st_ino for d in datasets for p in d.folder.iterdir()}, before)
        extra = other.folder / "notes.txt"
        extra.write_text("личный файл")
        with self.assertRaises(FileExistsError):
            main.run_pipeline(datasets, ["popularity"])
        self.assertEqual(extra.read_text(), "личный файл")
        self.assertEqual({p: p.stat().st_ino for p in before}, before)

    def test_rollback_if_second_dataset_cannot_be_published(self):
        other = replace(self.dataset, name="other", root=self.base / "other")
        datasets = (self.dataset, other)
        main.run_pipeline(datasets, ["popularity"])
        before = {p: p.stat().st_ino for d in datasets for p in d.folder.iterdir()}
        rename = Path.rename

        def fail_second(path, target):
            if path.name == "new" and target == other.folder:
                raise OSError("сбой публикации")
            return rename(path, target)

        with patch.object(Path, "rename", fail_second), self.assertRaisesRegex(OSError, "сбой публикации"):
            main.run_pipeline(datasets, ["item_knn"])
        self.assertEqual({p: p.stat().st_ino for d in datasets for p in d.folder.iterdir()}, before)

    def test_invalid_settings_before_download(self):
        with patch.object(main, "download", side_effect=AssertionError):
            for models in ((), ("unknown",)):
                with self.assertRaises(ValueError):
                    main.run_pipeline(self.dataset, models)
            for params in ({"test_start": VALIDATION}, {"validation_start": None},
                           {"test_start": True}, {"min_rating": 0}, {"validation_start": datetime(2023, 1, 1)}):
                with self.assertRaises(ValueError):
                    main.run_pipeline(replace(self.dataset, **params))
            with self.assertRaises(ValueError):
                main.run_pipeline((self.dataset, self.dataset))

    def test_empty_training_catalog_and_empty_holdout(self):
        for validation, test in ((CUTOFF - 10, CUTOFF - 9), (CUTOFF + 5, CUTOFF + 6)):
            dataset = replace(self.dataset, validation_start=validation, test_start=test)
            results = main.run_pipeline(dataset)["books"]
            for report in results.values():
                self.assertEqual(report.users.schema["top"], pl.List(pl.Int32))
                if test < CUTOFF:
                    self.assertEqual(report.data["items_in_catalog"], 0)
                    self.assertEqual(report.data["metrics"]["Recall@10"], 0)
                else:
                    self.assertEqual(report.data["users_evaluated"], 0)
                    self.assertIsNone(report.data["metrics"]["Recall@10"])

    def test_amazon_validation_and_test_windows_are_fourteen_days(self):
        for name in ("beauty", "books", "toys"):
            dataset = get_dataset(name)
            validation, test = dataset.split_boundaries()
            self.assertEqual(test - validation, 14 * 86400 * 1000)
            self.assertEqual(dataset.core_n, 4)


class LocalDatasetTest(unittest.TestCase):
    def test_prepares_real_reviews(self) -> None:
        for name in ("books", "beauty", "toys"):
            with self.subTest(dataset=name):
                dataset = get_dataset(name)
                source = dataset.root / dataset.reviews.path
                if not source.is_file():
                    self.skipTest(f"Нет локального файла {source}")
                with source.open("rb") as stream:
                    lines = list(islice(stream, 20_000))
                with tempfile.TemporaryDirectory() as temporary, redirect_stdout(StringIO()):
                    root = Path(temporary)
                    raw = root / dataset.reviews.path
                    raw.parent.mkdir(parents=True)
                    raw.write_bytes(b"".join(lines))
                    # Образец заканчивается раньше полной категории. Сохраняем два окна по 14 суток.
                    end = transform.transform(raw)["timestamp"].max()
                    window = 14 * 86_400_000
                    sample = replace(dataset, root=root, reviews=source_file(raw, dataset.reviews.path),
                                     validation_start=end - 2 * window, test_start=end - window)
                    reports = main.run_pipeline(sample)[name]
                    parts = split.read_split(sample)
                    self.assertGreater(parts.validation.height, 0)
                    self.assertGreater(parts.test.height, 0)
                    fold = model_inputs.prepare_fold(parts, "validation")
                    self.check_output(sample.folder, fold, lines, sample)

                    test = model_inputs.prepare_fold(parts, "test")
                    for model, report in reports.items():
                        fitted = train.read_model(sample.folder / f"{model}.npz", sample)
                        restored = evaluate.evaluate(fitted, test)
                        self.assertEqual(restored.data["users_evaluated"], parts.test["user_id"].n_unique())
                        self.assertEqual(restored.data["metrics"], report.data["metrics"])
                        self.assertTrue(restored.users.equals(report.users))

    def check_output(self, folder, fold, lines, dataset):
        validation_start, test_start = dataset.split_boundaries()
        parts = {"train": [], "validation": [], "test": []}
        for line in lines:
            review = json.loads(line)
            user, item = review["user_id"], review["parent_asin"]
            timestamp, rating = review["timestamp"], review["rating"]
            if user and item and timestamp is not None and rating is not None and 1 <= rating <= 5:
                part = "train" if timestamp < validation_start else "validation" if timestamp < test_start else "test"
                parts[part].append((user, item, rating, timestamp))
        for part, rows in parts.items():
            self.assertEqual(Counter(pl.read_parquet(folder / f"{part}.parquet").rows()), Counter(rows))

        reviewers = Counter(item for _, item in {(u, i) for u, i, _, _ in parts["train"]})
        train = [row for row in parts["train"] if reviewers[row[1]] >= dataset.core_n]
        users = sorted({user for user, _, _, _ in train})
        items = sorted({item for _, item, _, _ in train})
        user_ids = {user: idx for idx, user in enumerate(users)}
        item_ids = {item: idx for idx, item in enumerate(items)}
        self.assertEqual(fold.axes["user"].rows(), list(user_ids.items()))
        self.assertEqual(fold.axes["item"].rows(), list(item_ids.items()))
        positive = {(u, i) for u, i, r, _ in train if r >= dataset.min_rating}
        expected = {(user_ids[u], item_ids[i]) for u, i in positive}
        user_items = MODELS["als"].prepare(fold)
        item_users = MODELS["item_knn"].prepare(fold)
        self.assertEqual(user_items.shape, (len(users), len(items)))
        self.assertEqual(set(zip(*user_items.nonzero())), expected)
        self.assertEqual((user_items.T != item_users).nnz, 0)
        np.testing.assert_array_equal(user_items.data, np.ones(len(positive), dtype=np.float32))
        counts = Counter(item for _, item in positive)
        self.assertEqual(MODELS["popularity"].prepare(fold).tolist(), [counts[item] for item in items])
