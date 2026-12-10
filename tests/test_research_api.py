import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
from scipy.sparse import load_npz

from pipeline import als, download, item_knn, main, popularity, split, train, transform
from pipeline.tools import artifacts, defaults
from pipeline.tools.configs import load_dataset, read_toml
from pipeline.tools.defaults import save_defaults
from test_pipeline import CUTOFF, INVALID, PROJECT, TEST, TRAIN, VALIDATION, payload, source_config, write_config


class ResearchApiTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(redirect_stderr(StringIO()))
        self.project = self.base / "project"
        self.root = self.project / "data"
        shutil.copytree(PROJECT / "pipeline", self.project / "pipeline",
                        ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copyfile(PROJECT / "main.py", self.project / "main.py")
        datasets = self.project / "configs" / "datasets"
        datasets.mkdir(parents=True)
        self.books, self.toys = (datasets / f"{name}.toml" for name in ("books", "toys"))
        raw = self.base / "reviews.jsonl"
        raw.write_bytes(payload(TRAIN + TEST + INVALID))
        for path, factors in ((self.books, 24), (self.toys, 48)):
            write_config(path, self.root, source_config(raw, f"raw/{path.stem}.jsonl"),
                         rules=("min_rating = 2 # Порог", "validation_start = 2022-12-31T23:59:58Z # Начало validation",
                                "test_start = 2022-12-31T23:59:59Z # Граница",
                                "[training.als]", f"factors = {factors} # Размер факторов",
                                "[notes]", 'path = "../notes" # Пользовательский путь'))
        self.outside = self.base / "elsewhere"
        self.outside.mkdir()

    def cli(self, *args: Path | str) -> str:
        return self.fresh_process(self.project / "main.py", *args)

    def fresh_process(self, *args: Path | str) -> str:
        pythonpath = os.pathsep.join(filter(None, (str(self.project), os.environ.get("PYTHONPATH"))))
        result = subprocess.run([sys.executable, "-B", *args], cwd=self.outside, text=True,
                                env={**os.environ, "PYTHONPATH": pythonpath},
                                capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def test_branches_then_save_a_and_reproduce_with_cli(self) -> None:
        self.cli("--model", "als")
        alias_events = artifacts.latest(self.root / "transform", "books")
        alias_split = artifacts.latest(self.root / "split", "books")
        alias_als = artifacts.latest(self.root / "model_inputs/als/train", "books")
        links = (alias_events, alias_split, alias_als)
        before_links = [path.readlink() for path in links]
        before_toml = {path: path.read_bytes() for path in (self.books, self.toys)}

        events = transform.transform(download.download(self.books))
        early = split.split(events, validation_start=VALIDATION, timestamp=CUTOFF)
        later = split.split(events, validation_start=CUTOFF + 1, test_start=CUTOFF + 2)
        a = als.prepare(early, min_rating=4)
        b = als.prepare(later, min_rating=5)
        counts = popularity.prepare(early, min_rating=4)
        knn = item_knn.prepare(early, min_rating=4)
        with patch.object(pl, "scan_parquet", side_effect=AssertionError("кэш не должен читать Parquet")):
            cached_events = transform.transform(download.download(self.books))
            cached_split = split.split(cached_events, validation_start=VALIDATION, test_start=CUTOFF)
            again = als.prepare(cached_split, min_rating=4)
        self.assertEqual(again, a)
        self.assertEqual(before_links, [path.readlink() for path in links])
        self.assertEqual(before_toml, {path: path.read_bytes() for path in before_toml})
        self.assertNotEqual(early.train, later.train)
        self.assertNotEqual(a.data, b.data)
        for actual, expected in ((events.events, TRAIN + TEST), (early.train, TRAIN), (early.test, TEST),
                                 (early.validation, []), (later.train, TRAIN + TEST[:1]),
                                 (later.validation, TEST[1:]), (later.test, [])):
            self.assertEqual(Counter(pl.read_parquet(actual).rows()), Counter(expected))
        self.assertEqual(pl.read_parquet(counts.data).rows(), [("x", 2), ("y", 0), ("z", 0)])
        self.assertEqual(pl.read_parquet(a.users).rows(), [("a", 0), ("b", 1)])
        self.assertEqual(pl.read_parquet(a.items).rows(), [("x", 0), ("y", 1), ("z", 2)])
        np.testing.assert_array_equal(load_npz(a.data).toarray(), [[1, 0, 0], [1, 0, 0]])
        np.testing.assert_array_equal(load_npz(b.data).toarray(), [[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]])
        np.testing.assert_array_equal(load_npz(knn.data).toarray(), load_npz(a.data).toarray().T)

        params = early.dataset.training_for("als")
        self.assertEqual(params, {"factors": 24})
        params["factors"] = 64
        chosen = dict(validation_start=early.validation_start, test_start=early.test_start,
                      min_rating=a.min_rating, training=params)
        updates = save_defaults(early.dataset, "als", **chosen)
        self.assertEqual(updates[self.books]["preparation.min_rating"], (2, 4))
        for name, value in (("validation_start", VALIDATION), ("test_start", CUTOFF)):
            self.assertIn(f"preparation.{name}", updates[self.books])
            self.assertEqual(int(updates[self.books][f"preparation.{name}"][1].timestamp() * 1000), value)
        self.assertEqual(updates[self.books]["training.als.factors"], (24, 64))
        self.assertEqual(save_defaults(early.dataset, "als", **chosen), {})
        self.assertIn("min_rating = 4 # Порог".encode(), self.books.read_bytes())
        self.assertIn("test_start = 2023-01-01T00:00:00Z # Граница".encode(), self.books.read_bytes())
        self.assertIn("factors = 64 # Размер факторов".encode(), self.books.read_bytes())
        self.assertEqual(self.books.read_bytes().split(b"[notes]", 1)[1], before_toml[self.books].split(b"[notes]", 1)[1])
        self.assertEqual(read_toml(self.books)["reviews"], early.dataset.options["reviews"])
        self.assertEqual(before_toml[self.toys], self.toys.read_bytes())
        self.assertEqual(load_dataset(self.toys).training_for("als"), {"factors": 48})

        changed = [line.split(":")[0] for line in self.cli("--model", "als").splitlines() if "готово" in line]
        self.assertEqual(changed, ["trained/als/train/books", "runs/als/validation/books"])
        self.assertEqual(alias_events.resolve(), events.events.parent)
        self.assertEqual(alias_split.resolve(), early.train.parent)
        self.assertEqual(alias_als.resolve(), a.data.parent)
        self.assertEqual(artifacts.read_json(alias_split / "manifest.json")["recipe"]["test_start"], CUTOFF)
        self.assertEqual(artifacts.read_json(alias_als / "manifest.json")["recipe"]["min_rating"], 4)
        self.assertEqual(pl.read_parquet(alias_split / "train.parquet").rows(), pl.read_parquet(early.train).rows())
        self.assertEqual(pl.read_parquet(alias_als / "users.parquet").rows(), pl.read_parquet(a.users).rows())
        self.assertEqual(pl.read_parquet(alias_als / "items.parquet").rows(), pl.read_parquet(a.items).rows())
        np.testing.assert_array_equal(load_npz(alias_als / "user_items.npz").toarray(), load_npz(a.data).toarray())
        published = [path.readlink() for path in links]
        fresh = self.fresh_process("-c", """
from pipeline import main
from pipeline.tools.configs import load_dataset

for name in ("books", "toys"):
    config = load_dataset(name)
    print(f'{name} received {config.training_for("als")["factors"]}')
assert main.main() == 0
""", "--model", "als")
        self.assertIn("books received 64", fresh)
        self.assertIn("toys received 48", fresh)
        self.assertEqual(published, [path.readlink() for path in links])
        self.assertNotIn("готово", fresh)

    def test_local_train_and_explicit_defaults(self) -> None:
        events = transform.transform(download.download(self.books))
        early = split.split(events, validation_start=VALIDATION, timestamp=CUTOFF)
        a = als.prepare(early, min_rating=4)
        train = self.base / "my_train.parquet"
        shutil.copyfile(early.train, train)
        shutil.rmtree(self.root / "raw")
        early.test.unlink()
        early.validation.unlink()
        local = als.prepare(train, dataset=self.books, min_rating=a.min_rating)
        np.testing.assert_array_equal(load_npz(local.data).toarray(), load_npz(a.data).toarray())
        updates = save_defaults(self.books, "als", validation_start=VALIDATION, test_start=CUTOFF,
                                min_rating=a.min_rating, training=early.dataset.training_for("als"))
        self.assertEqual(updates[self.books]["preparation.min_rating"], (2, 4))
        result = self.fresh_process(self.project / "pipeline/als.py", self.books,
                                    "--train", train, "--min-rating", "5")
        self.assertIn("als/train/books: готово", result)
        alias = artifacts.latest(self.root / "model_inputs/als/train", "books")
        np.testing.assert_array_equal(load_npz(alias / "user_items.npz").toarray(), [[0, 0, 0], [1, 0, 0]])

    def test_failed_save_leaves_dataset_config_intact(self) -> None:
        chosen = dict(validation_start=VALIDATION, test_start=CUTOFF, min_rating=4, training={"factors": 64})
        before = self.books.read_bytes()

        with patch.object(defaults.Path, "replace", side_effect=OSError("ошибка записи")):
            with self.assertRaisesRegex(OSError, "ошибка записи"):
                save_defaults(self.books, "als", **chosen)
        self.assertEqual(before, self.books.read_bytes())
        with patch.object(defaults, "_commit") as commit:
            with self.assertRaisesRegex(ValueError, "недопустимое значение factors"):
                save_defaults(self.books, "als", **(chosen | {"training": {"factors": None}}))
            commit.assert_not_called()
        self.assertEqual(before, self.books.read_bytes())

    def test_training_overrides_keep_separate_versions(self) -> None:
        with patch.object(als, "prepare", wraps=als.prepare) as prepare:
            folders = main.run_pipeline(self.books, ["als", "als"])
        self.assertEqual(list(folders), ["als"])
        prepare.assert_called_once()

        original = (artifacts.latest(self.root / "trained/als/train", "books") / "model.npz").resolve()
        prepared = folders["als"] / "user_items.npz"
        variant = train.train(prepared, dataset=self.books, model="als", factors=96)
        self.assertNotEqual(original, variant)
        self.assertEqual(train.train(prepared, dataset=self.books, model="als"), original)
        self.assertEqual(load_dataset(self.books).training_for("als"), {"factors": 24})
