import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
from scipy.sparse import load_npz

from pipeline import api, main
from pipeline.tools import artifacts, defaults
from pipeline.tools.configs import load_model, read_toml
from test_pipeline import CUTOFF, INVALID, PROJECT, TEST, TRAIN, VALIDATION, payload, source_config, write_config


class ResearchApiTest(unittest.TestCase):
    def setUp(self):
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
        config_root = self.project / "configs"
        datasets, models = config_root / "datasets", config_root / "models"
        datasets.mkdir(parents=True)
        models.mkdir()
        self.model = models / "alternative-als.toml"
        self.model.write_text(
            '# Модель эксперимента\nmodel = "als"\n'
            '[training]\nfactors = 32 # Общий размер\n'
            '[datasets.books.training]\nfactors = 24 # Для Books\n'
            '[datasets.toys.training]\nfactors = 48 # Для Toys\n'
            '[notes]\npath = "../weights" # Пользовательский путь\n',
            encoding="utf-8",
        )
        self.books, self.toys = (datasets / f"{name}.toml" for name in ("books", "toys"))
        raw = self.base / "reviews.jsonl"
        raw.write_bytes(payload(TRAIN + TEST + INVALID))
        for path in (self.books, self.toys):
            write_config(path, self.root, source_config(raw, f"raw/{path.stem}.jsonl"),
                         rules=("min_rating = 2 # Порог", "validation_start = 2022-12-31T23:59:58Z # Начало validation",
                                "test_start = 2022-12-31T23:59:59Z # Граница",
                                "[notes]", 'path = "../notes" # Пользовательский путь'))
        self.outside = self.base / "elsewhere"
        self.outside.mkdir()

    def cli(self, *args):
        return self.fresh_process(self.project / "main.py", *args)

    def fresh_process(self, *args):
        pythonpath = os.pathsep.join(filter(None, (str(self.project), os.environ.get("PYTHONPATH"))))
        result = subprocess.run([sys.executable, "-B", *args], cwd=self.outside, text=True,
                                env={**os.environ, "PYTHONPATH": pythonpath},
                                capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def test_branches_then_save_a_and_reproduce_with_cli(self):
        self.cli()
        alias_events = artifacts.latest(self.root / "transform", "books")
        alias_split = artifacts.latest(self.root / "split", "books")
        alias_als = artifacts.latest(self.root / "model_inputs/als/train", "books")
        links = (alias_events, alias_split, alias_als)
        before_links = [path.readlink() for path in links]
        before_toml = {path: path.read_bytes() for path in (self.books, self.toys, self.model)}

        events = api.transform(api.download(self.books))
        early = api.split(events, validation_start=VALIDATION, timestamp=CUTOFF)
        later = api.split(events, validation_start=CUTOFF + 1, test_start=CUTOFF + 2)
        a = api.als(early, min_rating=4, model_config=self.model)
        b = api.als(later, min_rating=5, model_config=self.model)
        counts = api.popularity(early, min_rating=4)
        knn = api.item_knn(early, min_rating=4)
        with patch.object(pl, "scan_parquet", side_effect=AssertionError("кэш не должен читать Parquet")):
            again = api.als(api.split(api.transform(api.download(self.books)), validation_start=VALIDATION, timestamp=CUTOFF),
                            min_rating=4, model_config=self.model)
        self.assertEqual(again, a)
        self.assertEqual(before_links, [path.readlink() for path in links])
        self.assertEqual(before_toml, {path: path.read_bytes() for path in before_toml})
        self.assertNotEqual(early.train, later.train)
        self.assertNotEqual(a.matrix, b.matrix)
        for actual, expected in ((events.events, TRAIN + TEST), (early.train, TRAIN), (early.test, TEST),
                                 (early.validation, []), (later.train, TRAIN + TEST[:1]),
                                 (later.validation, TEST[1:]), (later.test, [])):
            self.assertEqual(Counter(pl.read_parquet(actual).rows()), Counter(expected))
        self.assertEqual(pl.read_parquet(counts.data).rows(), [("x", 2), ("y", 0), ("z", 0)])
        self.assertEqual(pl.read_parquet(a.users).rows(), [("a", 0), ("b", 1)])
        self.assertEqual(pl.read_parquet(a.items).rows(), [("x", 0), ("y", 1), ("z", 2)])
        np.testing.assert_array_equal(load_npz(a.matrix).toarray(), [[1, 0, 0], [1, 0, 0]])
        np.testing.assert_array_equal(load_npz(b.matrix).toarray(), [[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]])
        np.testing.assert_array_equal(load_npz(knn.matrix).toarray(), load_npz(a.matrix).toarray().T)

        def trainer(prepared, *, factors):
            self.assertEqual(prepared.matrix, a.matrix)
            return factors

        self.assertEqual(api.train(a, trainer).result, 24)
        chosen = api.train(a, trainer, factors=64)
        self.assertEqual(chosen.result, 64)
        updates = api.save_defaults(chosen)
        self.assertEqual(updates[self.books]["preparation.min_rating"], (2, 4))
        for name, value in (("validation_start", VALIDATION), ("test_start", CUTOFF)):
            self.assertIn(f"preparation.{name}", updates[self.books])
            self.assertEqual(int(updates[self.books][f"preparation.{name}"][1].timestamp() * 1000), value)
        self.assertEqual(updates[self.model]["datasets.books.training.factors"], (24, 64))
        self.assertEqual(api.save_defaults(chosen), {})
        self.assertIn("min_rating = 4 # Порог".encode(), self.books.read_bytes())
        self.assertIn("test_start = 2023-01-01T00:00:00Z # Граница".encode(), self.books.read_bytes())
        self.assertIn("factors = 64 # Для Books".encode(), self.model.read_bytes())
        for path in (self.books, self.model):
            self.assertEqual(path.read_bytes().split(b"[notes]", 1)[1], before_toml[path].split(b"[notes]", 1)[1])
        self.assertEqual(read_toml(self.books)["reviews"], a.recipe.dataset.options["reviews"])
        self.assertEqual(before_toml[self.toys], self.toys.read_bytes())
        self.assertEqual(load_model(self.model).training_for("toys"), {"factors": 48})
        self.assertEqual(read_toml(self.model)["training"], {"factors": 32})

        self.assertNotIn("готово", self.cli())
        self.assertEqual(alias_events.resolve(), events.events.parent)
        self.assertEqual(alias_split.resolve(), early.train.parent)
        self.assertEqual(alias_als.resolve(), a.data.parent)
        self.assertEqual(artifacts.read_json(alias_split / "manifest.json")["recipe"]["test_start"], CUTOFF)
        self.assertEqual(artifacts.read_json(alias_als / "manifest.json")["recipe"]["min_rating"], 4)
        self.assertEqual(pl.read_parquet(alias_split / "train.parquet").rows(), pl.read_parquet(a.train).rows())
        self.assertEqual(pl.read_parquet(alias_als / "users.parquet").rows(), pl.read_parquet(a.users).rows())
        self.assertEqual(pl.read_parquet(alias_als / "items.parquet").rows(), pl.read_parquet(a.items).rows())
        np.testing.assert_array_equal(load_npz(alias_als / "user_items.npz").toarray(), load_npz(a.matrix).toarray())
        final = api.als(early, mode="final", min_rating=4, model_config=self.model)
        self.assertEqual(api.save_defaults(api.train(final, lambda data, *, factors: factors, factors=64)), {})
        self.assertNotIn("готово", self.cli(self.books, self.model, "--mode", "final"))
        self.assertEqual(artifacts.latest(self.root / "model_inputs/als/final", "books").resolve(),
                         final.data.parent)
        published = [path.readlink() for path in links]
        fresh = self.fresh_process("-c", """
from pathlib import Path
import sys
from unittest.mock import patch
from pipeline import api, main

original = api.als
model_path = Path(sys.argv.pop(1))

def inspect(*args, **kwargs):
    prepared = original(*args, **kwargs)
    assert prepared.recipe.model_config == model_path
    trained = api.train(prepared, lambda data, *, factors: factors)
    print(f'{prepared.recipe.dataset.name} received {trained.result}')
    return prepared

with patch.object(api, 'als', inspect):
    assert main.main() == 0
""", self.model)
        self.assertIn("books received 64", fresh)
        self.assertIn("toys received 48", fresh)
        self.assertEqual(published, [path.readlink() for path in links])
        self.assertNotIn("готово", fresh)

    def test_local_train_and_explicit_recipe(self):
        events = api.transform(api.download(self.books))
        early = api.split(events, validation_start=VALIDATION, timestamp=CUTOFF)
        a = api.als(early, min_rating=4, model_config=self.model)
        self.assertEqual(api.save_defaults(a)[self.books]["preparation.min_rating"], (2, 4))
        train = self.base / "my_train.parquet"
        shutil.copyfile(a.train, train)
        shutil.rmtree(self.root / "raw")
        early.test.unlink()
        early.validation.unlink()
        local = api.als(train, dataset=self.books, model_config=self.model)
        np.testing.assert_array_equal(load_npz(local.matrix).toarray(), load_npz(a.matrix).toarray())

        with self.assertRaisesRegex(ValueError, "mode=final нужен трёхчастный Split"):
            api.als(train, dataset=self.books, model_config=self.model, mode="final")
        with self.assertRaisesRegex(ValueError, "Происхождение данных неизвестно"):
            api.save_defaults(local)
        with self.assertRaisesRegex(ValueError, "validation_start"):
            api.save_defaults(local.recipe)
        api.save_defaults(replace(local.recipe, validation_start=VALIDATION, timestamp=CUTOFF))
        result = self.fresh_process(self.project / "pipeline/als.py", self.books, self.model,
                                    "--train", train, "--min-rating", "5")
        self.assertIn("als/train/books: готово", result)
        alias = artifacts.latest(self.root / "model_inputs/als/train", "books")
        np.testing.assert_array_equal(load_npz(alias / "user_items.npz").toarray(), [[0, 0, 0], [1, 0, 0]])

    def test_failed_save_restores_pair(self):
        a = api.als(api.split(api.transform(api.download(self.books)), validation_start=VALIDATION, timestamp=CUTOFF),
                    min_rating=4, model_config=self.model)
        chosen = api.train(a, lambda data, *, factors: factors, factors=64)
        before = {path: path.read_bytes() for path in (self.books, self.model)}
        actual_replace = Path.replace

        def fail_second(path, target):
            if path.name == "new" and target == self.model:
                self.assertNotEqual(self.books.read_bytes(), before[self.books])
                raise OSError("проверка отката")
            return actual_replace(path, target)

        with patch.object(defaults.Path, "replace", fail_second), self.assertRaisesRegex(OSError, "отката"):
            api.save_defaults(chosen)
        self.assertEqual(before, {path: path.read_bytes() for path in before})
        with patch.object(defaults, "_commit") as commit:
            with self.assertRaises(ValueError):
                api.save_defaults(replace(chosen.recipe, training={"factors": None}))
            commit.assert_not_called()
        self.assertEqual(before, {path: path.read_bytes() for path in before})

    def test_two_model_configs_keep_their_own_settings(self):
        another = self.model.with_name("another.toml")
        another.write_text('model = "als"\n[training]\nfactors = 96\n')
        with patch.object(api, "als", wraps=api.als) as prepare:
            folders = main.run_pipeline(self.books, [self.model, another])
        self.assertEqual(list(folders), [str(self.model), str(another)])
        self.assertEqual(len(set(folders.values())), 1)
        settings = [call.kwargs["model_config"].training_for("books") for call in prepare.call_args_list]
        self.assertEqual(settings, [{"factors": 24}, {"factors": 96}])
