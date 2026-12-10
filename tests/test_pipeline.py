import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from itertools import islice
from pathlib import Path
from typing import Any
from urllib.request import Request
from unittest.mock import patch

import numpy as np
import polars as pl
from scipy.sparse import isspmatrix_csr, load_npz

from pipeline import als, download, item_knn, main, popularity, split, transform
from pipeline.tools import artifacts, files as file_tools, model_inputs
from pipeline.tools.configs import load_dataset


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


def source_config(source: Path, path: str) -> dict[str, Any]:
    return {"path": path, "url": source.as_uri(), "size": source.stat().st_size,
            "sha256": file_tools.sha256(source)}


def write_config(
    config_path: Path, root: Path, reviews: Mapping[str, Any], meta: Mapping[str, Any] | None = None,
    rules: Iterable[str] | None = None,
) -> Path:
    lines = [f"root = {json.dumps(os.path.relpath(root, config_path.parent))}"]
    for name, info in (("reviews", reviews), ("meta", meta)):
        if info is not None:
            lines += [f"[{name}]", *(f"{key} = {json.dumps(value)}" for key, value in info.items())]
    lines += ["[preparation]", *(rules or
              ("min_rating = 4", f"validation_start = {VALIDATION}", "test_start = 2023-01-01T03:00:00+03:00"))]
    config_path.write_text("\n".join(lines) + "\n")
    return config_path


def replace_same_size(path: Path, data: bytes) -> None:
    """Изменить содержимое файла, сохранив его размер и время модификации."""
    before = path.stat()
    if len(data) != before.st_size:
        raise ValueError("Размер данных должен совпадать")
    path.write_bytes(data)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


class PipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / "data"
        self.origin = self.base / "reviews.jsonl"
        self.origin.write_bytes(payload(TRAIN + TEST + INVALID))
        self.meta = self.base / "meta.jsonl"
        self.meta.write_text('{"parent_asin": "x"}\n')
        self.reviews = source_config(self.origin, "raw/review_categories/books.jsonl")
        self.metadata = source_config(self.meta, "raw/meta_categories/meta_books.jsonl")
        self.config = write_config(self.base / "books.toml", self.root, self.reviews, self.metadata)
        self.raw = self.root / self.reviews["path"]
        self.journal = self.root / "raw/verified.json"
        for redirect in (redirect_stdout, redirect_stderr):
            stream = redirect(StringIO())
            stream.__enter__()
            self.addCleanup(stream.__exit__, None, None, None)

    def test_journal_requires_download_when_missing_or_mismatched(self) -> None:
        self.raw.parent.mkdir(parents=True)
        self.raw.write_bytes(self.origin.read_bytes())
        with patch.object(download, "download_file", wraps=download.download_file) as fetch:
            download.ensure_file(self.root, self.reviews)
        fetch.assert_called_once()
        expected = {"size": self.reviews["size"], "sha256": self.reviews["sha256"],
                    "local": file_tools.file_signature(self.raw)}

        def record() -> dict[str, Any]:
            return json.loads(self.journal.read_text())["files"][self.reviews["path"]]

        self.assertEqual(record(), expected)
        with (patch.object(download, "urlopen", side_effect=AssertionError("Повторная загрузка")),
              patch.object(download, "sha256", side_effect=AssertionError("Полное чтение"))):
            download.ensure_file(self.root, {**self.reviews, "url": "https://example.invalid"})

        for mismatch in ("no journal", "no record", "wrong key", "sha256", "size",
                         "no file", "same size and mtime"):
            with self.subTest(mismatch=mismatch):
                journal = json.loads(self.journal.read_text())
                files = journal["files"]
                if mismatch == "no journal":
                    self.journal.unlink()
                elif mismatch == "no record":
                    files.clear()
                elif mismatch == "wrong key":
                    files["raw/other.jsonl"] = files.pop(self.reviews["path"])
                elif mismatch == "sha256":
                    files[self.reviews["path"]]["sha256"] = "0" * 64
                elif mismatch == "size":
                    files[self.reviews["path"]]["size"] += 1
                elif mismatch == "no file":
                    self.raw.unlink()
                else:
                    replace_same_size(self.raw, b"!" * self.reviews["size"])
                if mismatch != "no journal":
                    self.journal.write_text(json.dumps(journal))
                with patch.object(download, "download_file", wraps=download.download_file) as fetch:
                    download.ensure_file(self.root, self.reviews)
                fetch.assert_called_once()
                self.assertEqual(self.raw.read_bytes(), self.origin.read_bytes())
                self.assertEqual(record()["local"], file_tools.file_signature(self.raw))

    def test_migrates_only_exact_legacy_records(self) -> None:
        self.raw.parent.mkdir(parents=True)
        self.raw.write_bytes(self.origin.read_bytes())
        other = self.raw.with_name("other.jsonl")
        other.write_bytes(self.origin.read_bytes())
        record = {"path": self.reviews["path"], "sha256": self.reviews["sha256"],
                  **file_tools.file_signature(self.raw)}
        legacy = self.journal.with_suffix(".jsonl")
        old_contents = json.dumps(record) + "\n" + json.dumps({**record, "path": "raw/review_categories/other.jsonl"})
        legacy.write_text(old_contents)
        with (patch.object(download, "urlopen", side_effect=AssertionError),
              patch.object(download, "sha256", side_effect=AssertionError)):
            download.ensure_file(self.root, self.reviews)
        self.assertEqual(legacy.read_text(), old_contents)
        self.assertEqual(list(json.loads(self.journal.read_text())["files"]), [self.reviews["path"]])

        self.journal.unlink()
        replace_same_size(self.raw, b"!" * self.reviews["size"])
        with patch.object(download, "download_file", wraps=download.download_file) as fetch:
            download.ensure_file(self.root, self.reviews)
        fetch.assert_called_once()

    def test_download_confines_files_to_raw(self) -> None:
        for path in ("outside.jsonl", "raw/../outside.jsonl", str(self.raw), "raw/verified.json"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "внутри raw"):
                download.ensure_file(self.root, {**self.reviews, "path": path})
        self.root.mkdir()
        (self.root / "raw").symlink_to(self.base)
        with self.assertRaisesRegex(ValueError, "Символьная ссылка"):
            download.ensure_file(self.root, self.reviews)

    def test_wrong_digest_never_published(self) -> None:
        source = {**self.reviews, "sha256": "0" * 64}
        with self.assertRaisesRegex(ValueError, "отличается от конфига"):
            download.ensure_file(self.root, source)
        self.assertFalse(self.raw.exists())
        self.assertEqual(json.loads(self.journal.read_text())["files"], {})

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

    def test_parallel_ranges_keep_existing_prefix(self) -> None:
        self.raw.parent.mkdir(parents=True)
        source = {**self.reviews, "url": "https://huggingface.co/datasets/example/reviews"}
        partial = self.raw.with_suffix(f".{source['sha256'][:16]}.part")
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

    def test_stages_check_their_own_input(self) -> None:
        for function, error in ((transform.transform, "jsonl.*pipeline.download"),
                                (split.split, "events.parquet.*pipeline.transform"),
                                (als.prepare, "train.parquet.*pipeline.split")):
            with self.subTest(error=error), self.assertRaisesRegex(FileNotFoundError, error):
                function(dataset=self.config)
        self.raw.parent.mkdir(parents=True)
        self.raw.write_bytes(self.origin.read_bytes())
        with patch.object(download, "ensure_file", side_effect=AssertionError):
            event = transform.transform(dataset=self.config, publish=True).events
        self.assertTrue(event.is_file())
        self.assertFalse(self.journal.exists())
        self.assertFalse((self.root / "split").exists())

        raw_changed = payload(TRAIN + [("cold-user", "cold-item", 2, CUTOFF), TEST[1]] + INVALID)
        replace_same_size(self.raw, raw_changed)
        new_event = transform.transform(dataset=self.config, publish=True).events
        self.assertNotEqual(new_event, event)
        self.assertEqual(pl.read_parquet(new_event).tail(2)["rating"].to_list(), [2, 5])

    def latest(self, stage: str) -> Path:
        return artifacts.latest(self.root / stage, self.config.stem)

    def test_split_and_model_artifacts_match_manual_reference(self) -> None:
        folders = main.run_pipeline(self.config)
        events = pl.read_parquet(self.latest("transform") / "events.parquet")
        train, validation, test = (pl.read_parquet(self.latest("split") / f"{side}.parquet")
                                   for side in ("train", "validation", "test"))
        for table in (events, train, validation, test):
            self.assertEqual(table.schema, SCHEMA)
        self.assertEqual(events.columns, list(SCHEMA))
        self.assertEqual(Counter(train.rows()), Counter(TRAIN))
        self.assertTrue(validation.is_empty())
        self.assertEqual(Counter(test.rows()), Counter(TEST))
        self.assertEqual(Counter(events.rows()), Counter(train.rows() + validation.rows() + test.rows()))
        for folder in folders.values():
            self.assertEqual(pl.read_parquet(folder / "users.parquet").rows(), [("a", 0), ("b", 1)])
            self.assertEqual(pl.read_parquet(folder / "items.parquet").rows(), [("x", 0), ("y", 1), ("z", 2)])
        popularity_table = pl.read_parquet(folders["popularity"] / "popularity.parquet")
        self.assertEqual(popularity_table.columns, ["item_id", "popularity"])
        self.assertEqual(popularity_table.rows(), [("x", 2), ("y", 0), ("z", 0)])
        for model, name, shape, dtype, coordinates in (
            ("als", "user_items.npz", (2, 3), "float32", {(0, 0), (1, 0)}),
            ("item_knn", "item_users.npz", (3, 2), "bool", {(0, 0), (0, 1)}),
        ):
            matrix = load_npz(folders[model] / name)
            self.assertTrue(isspmatrix_csr(matrix))
            self.assertEqual(matrix.shape, shape)
            self.assertEqual(matrix.dtype, dtype)
            self.assertEqual(set(zip(*matrix.nonzero())), coordinates)
            self.assertEqual(matrix.data.tolist(), [1, 1])

    def test_boundaries_and_train_only_model_inputs(self) -> None:
        val = [("c", "w", 4, VALIDATION), ("c", "w", 4, VALIDATION),
               ("a", "x", 1, VALIDATION), ("b", "z", 5, VALIDATION + 1),
               ("d", "v", 1, CUTOFF - 1), ("c", "x", 4, CUTOFF - 1)]
        rows = [*TRAIN, *val, *TEST]
        path = self.base / "events.parquet"

        def build(current: Sequence[ReviewRow]) -> split.Split:
            pl.DataFrame(current, schema=SCHEMA, orient="row").write_parquet(path)
            return split.split(path, dataset=self.config, validation_start=VALIDATION, test_start=CUTOFF)

        def prepare(holdout: split.Split) -> dict[str, model_inputs.ModelInput]:
            return {name: stage.prepare(holdout) for name, stage in main.MODEL_STAGES.items()}

        holdout = build(rows)
        self.assertEqual((holdout.validation_start, holdout.test_start), (VALIDATION, CUTOFF))
        combined = Counter()
        for file, expected in ((holdout.train, TRAIN), (holdout.validation, val), (holdout.test, TEST)):
            actual = pl.read_parquet(file)
            self.assertEqual(actual.schema, SCHEMA)
            self.assertEqual(Counter(actual.rows()), Counter(expected))
            combined.update(actual.rows())
        self.assertEqual(combined, Counter(rows))
        versions = artifacts.read_json(holdout.train.parent / "manifest.json")
        self.assertEqual({key: versions["recipe"][key] for key in ("validation_start", "test_start", "timestamp")},
                         {"validation_start": VALIDATION, "test_start": CUTOFF, "timestamp": CUTOFF})

        prepared = prepare(holdout)
        expected_versions = {"train": {"sha256": versions["files"]["train.parquet"]["sha256"]}}
        for ready in prepared.values():
            manifest = artifacts.read_json(ready.data.parent / "manifest.json")["recipe"]
            self.assertEqual(manifest["inputs"], expected_versions)
            self.assertEqual(pl.read_parquet(ready.users).rows(), [("a", 0), ("b", 1)])
            self.assertEqual(pl.read_parquet(ready.items).rows(), [("x", 0), ("y", 1), ("z", 2)])
        self.assertEqual(pl.read_parquet(prepared["popularity"].data).rows(), [("x", 2), ("y", 0), ("z", 0)])
        matrix = np.array([[1, 0, 0], [1, 0, 0]])
        np.testing.assert_array_equal(load_npz(prepared["als"].data).toarray(), matrix)
        np.testing.assert_array_equal(load_npz(prepared["item_knn"].data).toarray(), matrix.T)

        def outputs(prepared: Mapping[str, model_inputs.ModelInput]) -> dict[str, Path]:
            return {name: result.data for name, result in prepared.items()}

        changed_val = build([*rows, ("val-only", "new", 5, VALIDATION)])
        changed_test = build([*rows, ("test-only", "new", 5, CUTOFF)])
        for changed in (changed_val, changed_test):
            with patch.object(pl, "scan_parquet", side_effect=AssertionError("кэш не должен читать Parquet")):
                self.assertEqual(outputs(prepare(changed)), outputs(prepared))
        self.assertEqual(Counter(pl.read_parquet(holdout.validation).rows()), Counter(val))

    def test_split_rejects_missing_invalid_and_conflicting_boundaries(self) -> None:
        events = transform.transform(download.download(self.config))
        for overrides, message in (
            ({"validation_start": CUTOFF}, "validation_start < test_start"),
            ({"validation_start": CUTOFF + 1}, "validation_start < test_start"),
            ({"test_start": CUTOFF, "timestamp": CUTOFF + 1}, "разные границы test"),
            ({"test_start": True}, "Unix в миллисекундах"),
        ):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, message):
                split.split(events, **overrides)
        self.assertEqual(split.split(events, test_start=CUTOFF, timestamp=CUTOFF).test_start, CUTOFF)

        for name in ("validation_start", "test_start"):
            original = self.config.read_text()
            self.config.write_text("".join(line for line in original.splitlines(keepends=True)
                                           if not line.startswith(f"{name} = ")))
            with self.subTest(missing=name), self.assertRaisesRegex(ValueError, f"preparation.{name}"):
                split.split(events.events, dataset=self.config)
            self.config.write_text(original)
        self.config.write_text(original.replace(f"validation_start = {VALIDATION}",
                                                "validation_start = 2022-01-01T00:00:00"))
        with self.assertRaisesRegex(ValueError, "часовой пояс"):
            split.split(events.events, dataset=self.config)
        self.assertEqual(split.split(events.events, dataset=self.config, validation_start=VALIDATION).test_start, CUTOFF)

    def test_old_split_and_model_artifacts_do_not_supply_new_inputs(self) -> None:
        previous = self.root / "legacy_split"
        previous.mkdir(parents=True)
        train = previous / "train.parquet"
        pl.DataFrame(TRAIN, schema=SCHEMA, orient="row").write_parquet(train)
        file_tools.write_json(previous / "manifest.json", {
            "recipe": {"version": 1, "events": {"sha256": "0" * 64}, "timestamp": CUTOFF},
            "files": {"train.parquet": {}, "test.parquet": {}},
        })
        artifacts.update_link(self.latest("split"), previous)
        old_model = self.root / "legacy_als"
        old_model.mkdir()
        artifacts.update_link(self.latest("model_inputs/als"), old_model)
        for kwargs in ({}, {"source": train}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, "трёхчастн"):
                als.prepare(dataset=self.config, **kwargs)
        self.assertFalse(self.latest("model_inputs/als/train").exists())

        folders = main.run_pipeline(self.config)
        self.assertEqual(self.latest("model_inputs/als").resolve(), old_model)
        for name, folder in folders.items():
            self.assertEqual(self.latest(f"model_inputs/{name}/train").resolve(), folder)
        for part in ("validation", "test"):
            with self.subTest(part=part), self.assertRaisesRegex(ValueError, "нужен train.parquet"):
                als.prepare(self.latest("split") / f"{part}.parquet", dataset=self.config)

    def test_train_change_during_build_preserves_alias(self) -> None:
        folders = main.run_pipeline(self.config)
        alias = self.latest("model_inputs/als/train")
        split_folder = self.latest("split").resolve()
        write_axes = model_inputs.write_axes

        def modify_train(events: pl.LazyFrame, work: Path) -> dict[str, pl.LazyFrame]:
            axes = write_axes(events, work)
            (split_folder / "train.parquet").touch()
            return axes

        with patch.object(model_inputs, "write_axes", side_effect=modify_train):
            with self.assertRaisesRegex(RuntimeError, "изменился во время подготовки.*train.parquet"):
                als.prepare(dataset=self.config, min_rating=5)
        self.assertEqual(alias.resolve(), folders["als"])
        self.assertTrue((alias / "user_items.npz").is_file())

    def test_empty_split_and_train_without_positives(self) -> None:
        rows = [(u, i, min(r, 4), t) for u, i, r, t in TRAIN] + TEST
        self.origin.write_bytes(payload(rows))
        write_config(self.config, self.root, source_config(self.origin, self.reviews["path"]),
                     rules=("min_rating = 5", f"validation_start = {VALIDATION}", "test_start = 2023-01-01T00:00:00Z"))
        for cutoff, shape, counts in ((CUTOFF - 20, (0, 0), []), (CUTOFF, (2, 3), [0, 0, 0])):
            with self.subTest(cutoff=cutoff):
                folders = main.run_pipeline(self.config, validation_start=cutoff - 2, timestamp=cutoff)
                train = pl.read_parquet(self.latest("split") / "train.parquet")
                self.assertEqual(train.schema, SCHEMA)
                self.assertEqual(train.height, 0 if shape == (0, 0) else len(TRAIN))
                self.assertEqual(load_npz(folders["als"] / "user_items.npz").shape, shape)
                self.assertEqual(load_npz(folders["item_knn"] / "item_users.npz").shape, shape[::-1])
                self.assertEqual(load_npz(folders["als"] / "user_items.npz").nnz, 0)
                table = pl.read_parquet(folders["popularity"] / "popularity.parquet")
                self.assertEqual(table["popularity"].to_list(), counts)
        split.split(dataset=self.config, publish=True, timestamp=CUTOFF + 20)
        test = pl.read_parquet(self.latest("split") / "test.parquet")
        self.assertTrue(test.is_empty())
        self.assertEqual(test.schema, SCHEMA)

    def test_cache_hit_never_scans_inputs_or_outputs(self) -> None:
        folders = main.run_pipeline(self.config)
        with ExitStack() as stack:
            for module, name in ((download, "sha256"), (download, "urlopen"), (artifacts, "sha256"),
                                 (pl, "scan_ndjson"), (pl, "scan_parquet"), (pl, "read_parquet"),
                                 (transform, "write_events"), (split, "write_split"),
                                 (model_inputs, "write_axes")):
                stack.enter_context(patch.object(module, name, side_effect=AssertionError(name)))
            self.assertEqual(main.run_pipeline(self.config), folders)
            self.assertEqual(als.prepare(dataset=self.config, publish=True).data.parent, folders["als"])

    def test_repair_and_parameter_changes_only_rebuild_affected_stages(self) -> None:
        folders = main.run_pipeline(self.config)
        events = self.latest("transform").resolve()
        holdout = self.latest("split").resolve()
        train = holdout / "train.parquet"
        replace_same_size(train, b"!" * train.stat().st_size)
        with patch.object(split, "write_split", wraps=split.write_split) as calculate:
            repaired = main.run_pipeline(self.config)
        calculate.assert_called_once()
        self.assertEqual(repaired, folders)
        self.assertEqual(Counter(pl.read_parquet(self.latest("split") / "train.parquet").rows()), Counter(TRAIN))
        holdout = self.latest("split").resolve()
        (folders["item_knn"] / "item_users.npz").unlink()
        rebuilt = main.run_pipeline(self.config)
        self.assertEqual(rebuilt["als"], folders["als"])
        self.assertEqual(rebuilt["popularity"], folders["popularity"])
        self.assertNotEqual(rebuilt["item_knn"], folders["item_knn"])
        (events / "events.parquet").unlink()
        main.run_pipeline(self.config)
        self.assertNotEqual(self.latest("transform").resolve(), events)
        self.assertEqual(self.latest("split").resolve(), holdout)
        events = self.latest("transform").resolve()

        self.config.write_text(self.config.read_text().replace("min_rating = 4", "min_rating = 1"))
        lower = main.run_pipeline(self.config)
        self.assertEqual(self.latest("transform").resolve(), events)
        self.assertEqual(self.latest("split").resolve(), holdout)
        self.assertTrue(all(lower[m] != rebuilt[m] for m in lower))
        self.assertEqual(load_npz(lower["als"] / "user_items.npz").nnz, 4)
        later = main.run_pipeline(self.config, validation_start=CUTOFF + 1, test_start=CUTOFF + 2)
        self.assertEqual(self.latest("transform").resolve(), events)
        self.assertNotEqual(self.latest("split").resolve(), holdout)
        self.assertTrue(all(later[m] != lower[m] for m in later))

    def test_meta_and_test_only_changes(self) -> None:
        folders = main.run_pipeline(self.config)
        events = self.latest("transform").resolve()
        holdout = self.latest("split").resolve()
        self.meta.write_text('{"parent_asin": "other"}\n')
        meta = source_config(self.meta, self.metadata["path"])
        write_config(self.config, self.root, self.reviews, meta)
        with patch.object(transform, "write_events", side_effect=AssertionError):
            with patch.object(download, "download_file", wraps=download.download_file) as fetch:
                self.assertEqual(main.run_pipeline(self.config), folders)
        fetch.assert_called_once_with(meta["url"], unittest.mock.ANY, meta["size"])
        self.assertEqual(self.latest("transform").resolve(), events)
        self.assertEqual(self.latest("split").resolve(), holdout)

        self.origin.write_bytes(payload(TRAIN + [("new-test-user", "new-test-item", 5, CUTOFF + 1)]))
        reviews = source_config(self.origin, self.reviews["path"])
        write_config(self.config, self.root, reviews, meta)
        self.assertEqual(main.run_pipeline(self.config), folders)
        self.assertNotEqual(self.latest("split").resolve(), holdout)
        self.assertEqual(pl.read_parquet(self.latest("split") / "test.parquet").rows(),
                         [("new-test-user", "new-test-item", 5, CUTOFF + 1)])

    def test_standalone_model_only_reads_train_and_its_own_outputs(self) -> None:
        folders = main.run_pipeline(self.config)
        shutil.rmtree(self.root / "raw")
        (self.latest("split") / "test.parquet").unlink()
        (self.latest("split") / "validation.parquet").unlink()
        (folders["item_knn"] / "items.parquet").unlink()
        (folders["als"] / "user_items.npz").unlink()
        seen = []
        scan = pl.scan_parquet

        def check(path: Path | str, *args: Any, **kwargs: Any) -> pl.LazyFrame:
            seen.append(Path(path).name)
            self.assertNotIn(Path(path).name, {"events.parquet", "validation.parquet", "test.parquet"})
            self.assertNotIn(folders["item_knn"], Path(path).parents)
            return scan(path, *args, **kwargs)

        with patch.object(pl, "scan_parquet", side_effect=check):
            folder = als.prepare(dataset=self.config, publish=True).data.parent
        self.assertIn("train.parquet", seen)
        self.assertNotEqual(folder, folders["als"])
        self.assertEqual(load_npz(folder / "user_items.npz").shape, (2, 3))

    def test_failed_build_preserves_published_alias(self) -> None:
        main.run_pipeline(self.config)
        alias = self.latest("split")
        previous = alias.resolve()

        def fail(source: Path, work: Path, validation_start: int, test_start: int) -> None:
            (work / "train.parquet").touch()
            raise RuntimeError("interrupted")

        with patch.object(split, "write_split", side_effect=fail), self.assertRaisesRegex(RuntimeError, "interrupted"):
            split.split(dataset=self.config, publish=True, timestamp=CUTOFF + 1)
        self.assertEqual(alias.resolve(), previous)
        self.assertTrue((alias / "test.parquet").is_file())


class CliTest(unittest.TestCase):
    def test_commands_in_copy_with_local_sources(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            shutil.copytree(PROJECT / "pipeline", project / "pipeline", ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copyfile(PROJECT / "main.py", project / "main.py")
            dataset_configs = project / "configs/datasets"
            dataset_configs.mkdir(parents=True)
            root = project / "Amazon-Reviews-2023"
            reviews = project / "fixture_reviews.jsonl"
            reviews.write_bytes(payload(TRAIN + TEST))
            meta = project / "fixture_meta.jsonl"
            meta.write_text("{}\n")
            for name in ("books", "beauty", "toys"):
                write_config(dataset_configs / f"{name}.toml", root,
                             source_config(reviews, f"raw/review_categories/{name}.jsonl"),
                             source_config(meta, f"raw/meta_categories/{name}.jsonl"))

            def cli(*args: Path | str, cwd: Path = project, status: int = 0) -> str:
                result = subprocess.run([sys.executable, "-B", *args], cwd=cwd, text=True,
                                        capture_output=True, timeout=30)
                self.assertEqual(result.returncode, status, result.stdout + result.stderr)
                return result.stdout + result.stderr

            books, toys = (f"configs/datasets/{name}.toml" for name in ("books", "toys"))
            als_model = ("--model", "als")
            mixed = cli("main.py", books, *als_model, "--timestamp", str(CUTOFF))
            self.assertEqual(mixed.count("готово"), 7, mixed)
            self.assertIn("als/train/books", mixed)
            self.assertIn("trained/als/train/books: чтение матрицы взаимодействий", mixed)
            self.assertIn("trained/als/train/books: ALS — итерация 1/15", mixed)
            self.assertIn("trained/als/train/books: запись model.npz", mixed)
            self.assertIn("runs/als/validation/books: ранжирование — 0/0 пользователей", mixed)
            self.assertNotIn("item_knn", mixed)
            self.assertNotIn("beauty", mixed)
            self.assertNotIn("toys", mixed)
            self.assertFalse(artifacts.latest(root / "model_inputs/item_knn/train", "books").exists())
            self.assertEqual(pl.read_parquet(artifacts.latest(root / "split", "books") / "test.parquet").height, 2)
            # Убрать только данные копии, чтобы отдельно проверить холодный запуск по умолчанию.
            shutil.rmtree(root)

            cold = cli("main.py")
            self.assertEqual(cold.count("готово"), 39, cold)
            default_report = artifacts.latest(root / "runs/als/train", "books") / "metrics.json"
            self.assertEqual(artifacts.read_json(default_report)["k"], [3, 5, 10, 15, 20, 25, 30])
            repeat = cli(project / "main.py", cwd=dataset_configs)
            self.assertEqual(repeat.count("пропуск"), 39, repeat)
            self.assertNotIn("готово", repeat)
            self.assertNotIn("чтение матрицы взаимодействий", repeat)
            self.assertNotIn("ранжирование", repeat)

            trained = cli("-m", "pipeline.train", books, *als_model, "--model", "item_knn")
            self.assertIn("trained/als/train/books: пропуск", trained)
            self.assertIn("trained/item_knn/train/books: пропуск", trained)
            self.assertNotIn("popularity", trained)
            model_file = artifacts.latest(root / "trained/als/train", "books") / "model.npz"
            evaluated = cli("pipeline/evaluate.py", books, *als_model, "--model-file", model_file, "--k", "5")
            self.assertIn("runs/als/validation/books: готово", evaluated)
            report = artifacts.read_json(artifacts.latest(root / "runs/als/train", "books") / "metrics.json")
            self.assertEqual(report["metrics"], {"Recall@5": None, "NDCG@5": None, "Coverage@5": None})
            final = cli("main.py", books, *als_model, "--partition", "test")
            self.assertIn("als/train_validation/books: готово", final)
            self.assertIn("runs/als/test/books: готово", final)

            selected = cli("pipeline/main.py", books, toys)
            self.assertIn("popularity/train/books", selected)
            self.assertIn("popularity/train/toys", selected)
            self.assertNotIn("beauty", selected)
            only_model = cli("-m", "pipeline.main", *als_model)
            self.assertEqual({line.split(":")[0] for line in only_model.splitlines()
                              if line.startswith("als/")}, {"als/train/books", "als/train/beauty", "als/train/toys"})
            self.assertNotIn("item_knn", only_model)
            self.assertNotIn("popularity", only_model)

            for stage in ("download", "transform", "split", "popularity", "item_knn", "als"):
                with self.subTest(stage=stage):
                    self.assertIn("пропуск", cli(f"pipeline/{stage}.py", books))
                    self.assertIn("пропуск", cli("-m", f"pipeline.{stage}", books, toys))

            for entry_point in ("main.py", "pipeline/als.py"):
                self.assertIn("unrecognized arguments: --mode",
                              cli(entry_point, books, "--mode", "final", status=2))

            single = cli("-m", "pipeline.als")
            self.assertIn("als/train/beauty", single)
            outside_root = cli(project / "pipeline/als.py", project / books, cwd=dataset_configs)
            self.assertIn("als/train/books: пропуск", outside_root)
            self.assertIn("invalid choice", cli("main.py", books, "--model", "unknown", status=2))
            moved = cli("pipeline/split.py", books, "--timestamp", str(CUTOFF + 1), toys)
            self.assertIn("split/books: готово", moved)
            self.assertIn("split/toys: готово", moved)
            self.assertEqual(pl.read_parquet(artifacts.latest(root / "split", "books") / "test.parquet").height, 1)


class LocalDatasetTest(unittest.TestCase):
    def test_prepares_real_reviews(self) -> None:
        for name in ("books", "beauty", "toys"):
            with self.subTest(dataset=name):
                dataset = load_dataset(PROJECT / f"configs/datasets/{name}.toml")
                config = dataset.options
                source = dataset.root / config["reviews"]["path"]
                if not source.is_file():
                    self.skipTest(f"Нет локального файла {source}")
                with source.open("rb") as stream:
                    lines = list(islice(stream, 20_000))
                with tempfile.TemporaryDirectory() as temporary, redirect_stdout(StringIO()):
                    root = Path(temporary)
                    raw = root / config["reviews"]["path"]
                    raw.parent.mkdir(parents=True)
                    raw.write_bytes(b"".join(lines))
                    rules = config["preparation"]
                    config_path = write_config(root / f"{name}.toml", root,
                                               source_config(raw, config["reviews"]["path"]),
                                               rules=tuple(f"{k} = {v}" for k, v in (
                                                   ("validation_start", rules["validation_start"].isoformat()),
                                                   ("test_start", rules["test_start"].isoformat()),
                                                   ("min_rating", rules["min_rating"]),
                                               )))
                    events = transform.transform(dataset=config_path)
                    holdout = split.split(events)
                    models = {stage: module.prepare(holdout).data.parent
                              for stage, module in main.MODEL_STAGES.items()}
                    self.check_output(holdout.train.parent, models, lines, rules)

    def check_output(
        self, folder: Path, models: Mapping[str, Path], lines: Iterable[bytes], rules: Mapping[str, Any],
    ) -> None:
        validation_start = int(rules["validation_start"].timestamp() * 1000)
        test_start = int(rules["test_start"].timestamp() * 1000)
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

        train = parts["train"]
        users = sorted({user for user, _, _, _ in train})
        items = sorted({item for _, item, _, _ in train})
        user_ids = {user: idx for idx, user in enumerate(users)}
        item_ids = {item: idx for idx, item in enumerate(items)}
        for path in models.values():
            self.assertEqual(pl.read_parquet(path / "users.parquet").rows(), list(user_ids.items()))
            self.assertEqual(pl.read_parquet(path / "items.parquet").rows(), list(item_ids.items()))

        positive = {(u, i) for u, i, r, _ in train if r >= rules["min_rating"]}
        expected = {(user_ids[u], item_ids[i]) for u, i in positive}
        user_items = load_npz(models["als"] / "user_items.npz")
        item_users = load_npz(models["item_knn"] / "item_users.npz")
        self.assertEqual(user_items.shape, (len(users), len(items)))
        self.assertEqual(set(zip(*user_items.nonzero())), expected)
        self.assertEqual((user_items.T != item_users).nnz, 0)
        np.testing.assert_array_equal(user_items.data, np.ones(len(positive), dtype=np.float32))
        counts = Counter(item for _, item in positive)
        self.assertEqual(pl.read_parquet(models["popularity"] / "popularity.parquet").rows(),
                         [(item, counts[item]) for item in items])
