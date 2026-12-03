import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from itertools import islice
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
from scipy.sparse import isspmatrix_csr, load_npz

from pipeline import als, download, item_knn, main, popularity, split, transform
from pipeline.tools import artifacts, files as file_tools, model_inputs
from pipeline.tools.cli import read_config


PROJECT = Path(__file__).resolve().parents[1]
CUTOFF = 1672531200000
SCHEMA = {"user_id": pl.String, "item_id": pl.String, "rating": pl.Float64, "timestamp": pl.Int64}
TRAIN = [("a", "x", 4, CUTOFF - 1), ("a", "x", 4, CUTOFF - 1),
         ("a", "y", 1, CUTOFF - 1), ("b", "x", 5, CUTOFF - 2), ("b", "z", 2, CUTOFF - 2)]
TEST = [("cold-user", "cold-item", 1, CUTOFF), ("b", "x", 5, CUTOFF + 1)]
INVALID = [("", "y", 4, CUTOFF), ("a", None, 4, CUTOFF), ("b", "", 4, CUTOFF),
           ("a", "y", 0, CUTOFF), ("a", "y", 6, CUTOFF), ("a", "y", 4, None)]


def payload(rows):
    return "".join(json.dumps(dict(user_id=u, parent_asin=i, asin="variant", rating=r, timestamp=t))
                   + "\n" for u, i, r, t in rows).encode()


def source_config(source, path):
    return {"path": path, "url": source.as_uri(), "size": source.stat().st_size,
            "sha256": file_tools.sha256(source)}


def write_config(config_path, root, reviews, meta=None, rules=None):
    lines = [f"root = {json.dumps(os.path.relpath(root, config_path.parent))}"]
    for name, info in (("reviews", reviews), ("meta", meta)):
        if info is not None:
            lines += [f"[{name}]", *(f"{key} = {json.dumps(value)}" for key, value in info.items())]
    lines += ["[preparation]", *(rules or ("min_rating = 4", "test_start = 2023-01-01T03:00:00+03:00"))]
    config_path.write_text("\n".join(lines) + "\n")
    return config_path


def replace_same_size(path, data):
    before = path.stat()
    if len(data) != before.st_size:
        raise ValueError("Размер данных должен совпадать")
    path.write_bytes(data)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


class PipelineTest(unittest.TestCase):
    def setUp(self):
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

    def test_journal_requires_download_when_missing_or_mismatched(self):
        self.raw.parent.mkdir(parents=True)
        self.raw.write_bytes(self.origin.read_bytes())
        with patch.object(download, "download_file", wraps=download.download_file) as fetch:
            download.ensure_file(self.root, self.reviews)
        fetch.assert_called_once()
        expected = {"size": self.reviews["size"], "sha256": self.reviews["sha256"],
                    "local": file_tools.file_signature(self.raw)}

        def record():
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

    def test_migrates_only_exact_legacy_records(self):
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

    def test_download_confines_files_to_raw(self):
        for path in ("outside.jsonl", "raw/../outside.jsonl", str(self.raw), "raw/verified.json"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "внутри raw"):
                download.ensure_file(self.root, {**self.reviews, "path": path})
        self.root.mkdir()
        (self.root / "raw").symlink_to(self.base)
        with self.assertRaisesRegex(ValueError, "Символьная ссылка"):
            download.ensure_file(self.root, self.reviews)

    def test_wrong_digest_never_published(self):
        source = {**self.reviews, "sha256": "0" * 64}
        with self.assertRaisesRegex(ValueError, "отличается от конфига"):
            download.ensure_file(self.root, source)
        self.assertFalse(self.raw.exists())
        self.assertEqual(json.loads(self.journal.read_text())["files"], {})

    def test_resumes_after_interruption(self):
        body = self.origin.read_bytes()
        offsets = []

        def serve(request, **kwargs):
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

    def test_parallel_ranges_keep_existing_prefix(self):
        self.raw.parent.mkdir(parents=True)
        source = {**self.reviews, "url": "https://huggingface.co/datasets/example/reviews"}
        partial = self.raw.with_suffix(f".{source['sha256'][:16]}.part")
        body = self.origin.read_bytes()
        partial.write_bytes(body[:150])
        offsets = []

        def serve(request, **kwargs):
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

    def test_stages_check_their_own_input(self):
        for function, error in ((transform.prepare, "jsonl.*pipeline.download"),
                                (split.prepare, "events.parquet.*pipeline.transform"),
                                (als.prepare, "train.parquet.*pipeline.split")):
            with self.subTest(error=error), self.assertRaisesRegex(FileNotFoundError, error):
                function(self.config)
        self.raw.parent.mkdir(parents=True)
        self.raw.write_bytes(self.origin.read_bytes())
        with patch.object(download, "ensure_file", side_effect=AssertionError):
            event = transform.prepare(self.config) / "events.parquet"
        self.assertTrue(event.is_file())
        self.assertFalse(self.journal.exists())
        self.assertFalse((self.root / "split").exists())

        raw_changed = payload(TRAIN + [("cold-user", "cold-item", 2, CUTOFF), TEST[1]] + INVALID)
        replace_same_size(self.raw, raw_changed)
        new_event = transform.prepare(self.config) / "events.parquet"
        self.assertNotEqual(new_event, event)
        self.assertEqual(pl.read_parquet(new_event).tail(2)["rating"].to_list(), [2, 5])

    def latest(self, stage):
        return artifacts.latest(self.root / stage, self.config.stem)

    def test_split_and_model_artifacts_match_manual_reference(self):
        folders = main.run_pipeline(self.config)
        events = pl.read_parquet(self.latest("transform") / "events.parquet")
        train, test = (pl.read_parquet(self.latest("split") / f"{side}.parquet") for side in ("train", "test"))
        for table in (events, train, test):
            self.assertEqual(table.schema, SCHEMA)
        self.assertEqual(events.columns, list(SCHEMA))
        self.assertEqual(Counter(train.rows()), Counter(TRAIN))
        self.assertEqual(Counter(test.rows()), Counter(TEST))
        self.assertEqual(Counter(events.rows()), Counter(train.rows() + test.rows()))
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

    def test_empty_split_and_train_without_positives(self):
        rows = [(u, i, min(r, 4), t) for u, i, r, t in TRAIN] + TEST
        self.origin.write_bytes(payload(rows))
        write_config(self.config, self.root, source_config(self.origin, self.reviews["path"]),
                     rules=("min_rating = 5", "test_start = 2023-01-01T00:00:00Z"))
        for cutoff, shape, counts in ((CUTOFF - 20, (0, 0), []), (CUTOFF, (2, 3), [0, 0, 0])):
            with self.subTest(cutoff=cutoff):
                folders = main.run_pipeline(self.config, timestamp=cutoff)
                train = pl.read_parquet(self.latest("split") / "train.parquet")
                self.assertEqual(train.schema, SCHEMA)
                self.assertEqual(train.height, 0 if shape == (0, 0) else len(TRAIN))
                self.assertEqual(load_npz(folders["als"] / "user_items.npz").shape, shape)
                self.assertEqual(load_npz(folders["item_knn"] / "item_users.npz").shape, shape[::-1])
                self.assertEqual(load_npz(folders["als"] / "user_items.npz").nnz, 0)
                table = pl.read_parquet(folders["popularity"] / "popularity.parquet")
                self.assertEqual(table["popularity"].to_list(), counts)
        split.prepare(self.config, timestamp=CUTOFF + 20)
        test = pl.read_parquet(self.latest("split") / "test.parquet")
        self.assertTrue(test.is_empty())
        self.assertEqual(test.schema, SCHEMA)

    def test_cache_hit_never_scans_inputs_or_outputs(self):
        folders = main.run_pipeline(self.config)
        with ExitStack() as stack:
            for module, name in ((download, "sha256"), (download, "urlopen"), (artifacts, "sha256"),
                                 (pl, "scan_ndjson"), (pl, "scan_parquet"), (pl, "read_parquet"),
                                 (transform, "write_events"), (split, "write_split"),
                                 (model_inputs, "write_axes")):
                stack.enter_context(patch.object(module, name, side_effect=AssertionError(name)))
            self.assertEqual(main.run_pipeline(self.config), folders)
            self.assertEqual(als.prepare(self.config), folders["als"])

    def test_repair_and_parameter_changes_only_rebuild_affected_stages(self):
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
        later = main.run_pipeline(self.config, timestamp=CUTOFF + 1)
        self.assertEqual(self.latest("transform").resolve(), events)
        self.assertNotEqual(self.latest("split").resolve(), holdout)
        self.assertTrue(all(later[m] != lower[m] for m in later))

    def test_meta_and_test_only_changes(self):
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

    def test_standalone_model_only_reads_train_and_its_own_outputs(self):
        folders = main.run_pipeline(self.config)
        shutil.rmtree(self.root / "raw")
        (self.latest("split") / "test.parquet").unlink()
        (folders["item_knn"] / "items.parquet").unlink()
        (folders["als"] / "user_items.npz").unlink()
        seen = []
        scan = pl.scan_parquet

        def check(path, *args, **kwargs):
            seen.append(Path(path).name)
            self.assertNotIn(Path(path).name, {"events.parquet", "test.parquet"})
            self.assertNotIn(folders["item_knn"], Path(path).parents)
            return scan(path, *args, **kwargs)

        with patch.object(pl, "scan_parquet", side_effect=check):
            folder = als.prepare(self.config)
        self.assertIn("train.parquet", seen)
        self.assertNotEqual(folder, folders["als"])
        self.assertEqual(load_npz(folder / "user_items.npz").shape, (2, 3))

    def test_failed_build_preserves_published_alias(self):
        main.run_pipeline(self.config)
        alias = self.latest("split")
        previous = alias.resolve()

        def fail(source, work, timestamp):
            (work / "train.parquet").touch()
            raise RuntimeError("interrupted")

        with patch.object(split, "write_split", side_effect=fail), self.assertRaisesRegex(RuntimeError, "interrupted"):
            split.prepare(self.config, timestamp=CUTOFF + 1)
        self.assertEqual(alias.resolve(), previous)
        self.assertTrue((alias / "test.parquet").is_file())


class CliTest(unittest.TestCase):
    def test_commands_in_copy_with_local_sources(self):
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            shutil.copytree(PROJECT / "pipeline", project / "pipeline", ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copyfile(PROJECT / "main.py", project / "main.py")
            shutil.copytree(PROJECT / "configs/models", project / "configs/models")
            dataset_configs = project / "configs/datasets"
            dataset_configs.mkdir()
            root = project / "Amazon-Reviews-2023"
            reviews = project / "fixture_reviews.jsonl"
            reviews.write_bytes(payload(TRAIN + TEST))
            meta = project / "fixture_meta.jsonl"
            meta.write_text("{}\n")
            for name in ("books", "beauty", "toys"):
                write_config(dataset_configs / f"{name}.toml", root,
                             source_config(reviews, f"raw/review_categories/{name}.jsonl"),
                             source_config(meta, f"raw/meta_categories/{name}.jsonl"))

            def cli(*args, cwd=project):
                result = subprocess.run([sys.executable, "-B", *args], cwd=cwd, text=True,
                                        capture_output=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                return result.stdout + result.stderr

            books, toys = (f"configs/datasets/{name}.toml" for name in ("books", "toys"))
            als_config = "configs/models/als.toml"
            mixed = cli("main.py", books, als_config, "--timestamp", str(CUTOFF))
            self.assertEqual(mixed.count("готово"), 5, mixed)
            self.assertIn("als/books", mixed)
            self.assertNotIn("item_knn", mixed)
            self.assertNotIn("beauty", mixed)
            self.assertNotIn("toys", mixed)
            self.assertFalse(artifacts.latest(root / "model_inputs/item_knn", "books").exists())
            self.assertEqual(pl.read_parquet(artifacts.latest(root / "split", "books") / "test.parquet").height, 2)
            # Убрать только данные копии, чтобы отдельно проверить холодный запуск по умолчанию.
            shutil.rmtree(root)

            cold = cli("main.py")
            self.assertEqual(cold.count("готово"), 21, cold)
            repeat = cli(project / "main.py", cwd=dataset_configs)
            self.assertEqual(repeat.count("пропуск"), 21, repeat)
            self.assertNotIn("готово", repeat)

            selected = cli("pipeline/main.py", books, toys)
            self.assertIn("popularity/books", selected)
            self.assertIn("popularity/toys", selected)
            self.assertNotIn("beauty", selected)
            only_model = cli("-m", "pipeline.main", als_config)
            self.assertEqual({line.split(":")[0] for line in only_model.splitlines()
                              if line.startswith("als/")}, {"als/books", "als/beauty", "als/toys"})
            self.assertNotIn("item_knn", only_model)
            self.assertNotIn("popularity", only_model)

            for stage in ("download", "transform", "split", "popularity", "item_knn", "als"):
                with self.subTest(stage=stage):
                    self.assertIn("пропуск", cli(f"pipeline/{stage}.py", books))
                    self.assertIn("пропуск", cli("-m", f"pipeline.{stage}", books, toys))

            single = cli("-m", "pipeline.als", als_config)
            self.assertIn("als/beauty", single)
            outside_root = cli(project / "pipeline/als.py", project / books, cwd=dataset_configs)
            self.assertIn("als/books: пропуск", outside_root)
            excluded = cli("pipeline/item_knn.py", books, als_config)
            self.assertIn("пропуск по фильтру моделей", excluded)
            self.assertNotIn("item_knn/books", excluded)
            moved = cli("pipeline/split.py", books, "--timestamp", str(CUTOFF + 1), toys)
            self.assertIn("split/books: готово", moved)
            self.assertIn("split/toys: готово", moved)
            self.assertEqual(pl.read_parquet(artifacts.latest(root / "split", "books") / "test.parquet").height, 1)


class LocalDatasetTest(unittest.TestCase):
    def test_prepares_real_reviews(self):
        for name in ("books", "beauty", "toys"):
            with self.subTest(dataset=name):
                root, config = read_config(PROJECT / f"configs/datasets/{name}.toml")
                source = root / config["reviews"]["path"]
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
                                                   ("test_start", rules["test_start"].isoformat()),
                                                   ("min_rating", rules["min_rating"]),
                                               )))
                    events = transform.prepare(config_path) / "events.parquet"
                    folder = split.prepare(config_path, events=events)
                    train = folder / "train.parquet"
                    models = {stage: module.prepare(config_path, train=train)
                              for stage, module in main.MODEL_STAGES.items()}
                    self.check_output(folder, models, lines, rules)

    def check_output(self, folder, models, lines, rules):
        cutoff = int(rules["test_start"].timestamp() * 1000)
        train, test = [], []
        for line in lines:
            review = json.loads(line)
            user, item = review["user_id"], review["parent_asin"]
            timestamp, rating = review["timestamp"], review["rating"]
            if user and item and timestamp is not None and rating is not None and 1 <= rating <= 5:
                (train if timestamp < cutoff else test).append((user, item, rating, timestamp))
        self.assertEqual(Counter(pl.read_parquet(folder / "train.parquet").rows()), Counter(train))
        self.assertEqual(Counter(pl.read_parquet(folder / "test.parquet").rows()), Counter(test))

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
