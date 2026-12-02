import hashlib
import json
import tempfile
import unittest
from io import BytesIO
from itertools import islice
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
from scipy.sparse import load_npz

from pipeline import download, main, transform
from pipeline.common import sha256


class PipelineTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        rows = [("a", "x", 4, 1), ("a", "x", 5, 1), ("a", "y", 1, 1), ("b", "y", 4, 1),
                ("b", "x", 5, 2), ("a", "y", 5, 2), ("a", "new", 5, 2), ("new", "x", 5, 2),
                ("b", "x", 5, 3)]
        self.payload = "".join(json.dumps(dict(user_id=u, parent_asin=i, rating=r, timestamp=t*1000))
                               + "\n" for u,i,r,t in rows).encode()
        self.raw = self.root / "books.jsonl"
        self.raw.write_bytes(self.payload)
        self.config = self.root / "dataset.toml"
        self.config.write_text(f"""
root = "."
[reviews]
path = "books.jsonl"
url = "https://example.invalid/books"
size = {len(self.payload)}
sha256 = "{hashlib.sha256(self.payload).hexdigest()}"
[preparation]
min_rating = 4
validation_start = 1970-01-01T00:00:02Z
test_start = 1970-01-01T00:00:03Z
""")

    def test_bad_download_never_published(self):
        root, cfg = download.read_config(self.config)
        self.raw.unlink()
        with patch.object(download, "RETRIES", 1), patch.object(download, "urlopen", return_value=BytesIO(b"short")):
            with self.assertRaises(RuntimeError):
                download.ensure_file(root, cfg["reviews"])
        self.assertFalse(self.raw.exists())
        self.raw.write_bytes(b"!" * len(self.payload))
        with patch.object(download, "urlopen", return_value=BytesIO(self.payload)):
            download.ensure_file(root, cfg["reviews"])
        with patch.object(download, "urlopen", side_effect=AssertionError):
            self.assertEqual(download.ensure_file(root, cfg["reviews"]).read_bytes(), self.payload)

    def test_resumes_after_interruption(self):
        root, cfg = download.read_config(self.config)
        self.raw.unlink()
        size = len(self.payload)
        offsets = []

        def serve(request, **kwargs):
            start = int(request.get_header("Range").split("=")[1].split("-")[0])
            offsets.append(start)
            end = size - 1
            body = self.payload[start:end + 1]
            response = BytesIO(body[:50] if start == 0 else body)
            response.status = 206
            response.headers = {"Content-Range": f"bytes {start}-{end}/{size}"}
            return response

        with patch.object(download, "CHUNK_SIZE", 128), patch.object(download, "urlopen", side_effect=serve):
            with patch.object(download, "RETRIES", 1):
                with self.assertRaises(RuntimeError):
                    download.ensure_file(root, cfg["reviews"])
            self.assertFalse(self.raw.exists())
            download.ensure_file(root, cfg["reviews"])

        self.assertEqual(offsets[:2], [0, 50])
        self.assertEqual(self.raw.read_bytes(), self.payload)

    def test_parallel_ranges_keep_existing_prefix(self):
        root, cfg = download.read_config(self.config)
        self.raw.unlink()
        source = cfg["reviews"]
        source["url"] = "https://huggingface.co/datasets/example/reviews"
        partial = self.raw.with_suffix(f".{source['sha256'][:16]}.part")
        partial.write_bytes(self.payload[:150])
        offsets = []

        def serve(request, **kwargs):
            start, end = map(int, request.get_header("Range").split("=")[1].split("-"))
            offsets.append(start)
            response = BytesIO(self.payload[start:end + 1])
            response.status = 206
            response.headers = {"Content-Range": f"bytes {start}-{end}/{len(self.payload)}"}
            return response

        with patch.object(download, "CHUNK_SIZE", 128), patch.object(download, "urlopen", side_effect=serve):
            self.assertEqual(download.ensure_file(root, source).read_bytes(), self.payload)
        self.assertEqual(min(offsets), 150)
        self.assertTrue(all(offset % 128 == 0 for offset in offsets if offset != 150))
        self.assertFalse(partial.exists())

    def test_only_main_connects_stages(self):
        self.raw.unlink()
        with patch.object(download, "urlopen", side_effect=AssertionError):
            with self.assertRaises(FileNotFoundError):
                transform.prepare(self.config)
        with patch.object(download, "urlopen", return_value=BytesIO(self.payload)) as request:
            folder = main.run_pipeline(self.config)
        request.assert_called_once()
        self.assertEqual(self.raw.read_bytes(), self.payload)
        self.assertEqual(folder, transform.prepare(self.config))

    def test_main_downloads_metadata_even_if_prepared_data_exists(self):
        folder = transform.prepare(self.config)
        metadata = b'{"parent_asin": "x", "title": "Product X"}\n'
        self.config.write_text(self.config.read_text() + f"""
[meta]
path = "raw/meta_categories/meta_books.jsonl"
url = "https://example.invalid/meta_books"
size = {len(metadata)}
sha256 = "{hashlib.sha256(metadata).hexdigest()}"
""")
        with patch.object(download, "urlopen", return_value=BytesIO(metadata)) as request:
            self.assertEqual(main.run_pipeline(self.config), folder)
        request.assert_called_once()
        self.assertEqual(request.call_args.args[0].full_url, "https://example.invalid/meta_books")
        self.assertEqual((self.root / "raw/meta_categories/meta_books.jsonl").read_bytes(), metadata)
        with patch.object(download, "urlopen", side_effect=AssertionError):
            self.assertEqual(main.run_pipeline(self.config), folder)

    def test_download_failure_stops_pipeline(self):
        self.raw.unlink()
        with patch.object(download, "RETRIES", 1), patch.object(download, "urlopen", return_value=BytesIO(b"short")):
            with self.assertRaises(RuntimeError):
                main.run_pipeline(self.config)
        self.assertFalse((self.root / "prepared").exists())

    def test_model_selection_and_shared_split(self):
        full = main.run_pipeline(self.config)
        full_manifest = json.loads((full / "manifest.json").read_text())
        self.assertEqual(full_manifest["recipe"]["models"], ["als", "item_knn", "popularity"])

        names = {
            "als": "user_items.npz",
            "item_knn": "item_users.npz",
            "popularity": "item_counts.npy",
        }
        with patch.object(transform, "write_split", side_effect=AssertionError("Разбиение уже готово")):
            for model, filename in names.items():
                with self.subTest(model=model):
                    folder = main.run_pipeline(self.config, [model])
                    manifest = json.loads((folder / "manifest.json").read_text())
                    self.assertEqual(manifest["recipe"]["models"], [model])
                    self.assertEqual(manifest["recipe"]["split"], full_manifest["recipe"]["split"])
                    self.assertTrue((folder / "train.parquet").samefile(full / "train.parquet"))
                    self.assertEqual({name for name in names.values() if (folder / name).exists()}, {filename})
                    if filename.endswith(".npz"):
                        self.assertEqual((load_npz(folder / filename) != load_npz(full / filename)).nnz, 0)
                    else:
                        np.testing.assert_array_equal(np.load(folder / filename), np.load(full / filename))

    def test_cli_selects_datasets_and_models(self):
        config_dir = self.root / "configs"
        datasets_dir = config_dir / "datasets"
        models_dir = config_dir / "models"
        datasets_dir.mkdir(parents=True)
        models_dir.mkdir()
        datasets = tuple(datasets_dir / name for name in ("books.toml", "toys.toml"))
        for path in datasets:
            path.write_text(self.config.read_text())
        models = ("als", "item_knn", "popularity")
        for model in models:
            (models_dir / f"{model}.toml").write_text(f'model = "{model}"\n')
        als = models_dir / "als.toml"
        with patch.object(main, "CONFIGS", config_dir):
            for args, selected_datasets, selected_models in (
                ([], datasets, models),
                ([datasets[0]], datasets[:1], models),
                ([als], datasets, ("als",)),
                ([datasets[0], als], datasets[:1], ("als",)),
            ):
                with self.subTest(args=args):
                    self.assertEqual(main.select_configs(args), (selected_datasets, selected_models))

    def test_split_cache_and_repair(self):
        folder = transform.prepare(self.config)
        self.assertEqual(load_npz(folder / "item_users.npz").toarray().tolist(), [[1, 0], [0, 1]])
        self.assertEqual(load_npz(folder / "user_items.npz").toarray().tolist(), [[1, 0], [0, 1]])
        self.assertEqual(load_npz(folder / "seen_user_items.npz").getrow(0).indices.tolist(), [0, 1])
        np.testing.assert_array_equal(np.load(folder / "item_counts.npy"), [1, 1])
        for part in ("validation", "test"):
            self.assertEqual(pl.read_parquet(folder / f"{part}.parquet").rows(), [(1, 0)])
        self.raw.unlink()
        with patch.object(download, "urlopen", side_effect=AssertionError):
            with patch.object(transform, "write_split", side_effect=AssertionError):
                self.assertEqual(transform.prepare(self.config), folder)
            counts = folder / "item_counts.npy"
            counts.write_bytes(b"!" * counts.stat().st_size)
            self.assertEqual(transform.prepare(self.config), folder)
            np.testing.assert_array_equal(np.load(counts), [1, 1])
            self.config.write_text(self.config.read_text().replace("min_rating = 4", "min_rating = 1"))
            other = transform.prepare(self.config)
            self.assertNotEqual(other, folder)
            self.assertEqual(load_npz(other / "item_users.npz").toarray().tolist(), [[1, 0], [1, 1]])
            self.assertEqual(load_npz(other / "user_items.npz").toarray().tolist(), [[1, 1], [0, 1]])
            self.assertEqual(len(list((self.root / "processed").glob("*/events.parquet"))), 1)


class LocalDatasetTest(unittest.TestCase):
    def test_prepares_real_reviews(self):
        project = Path(__file__).resolve().parents[1]
        for name in ("books", "beauty", "toys"):
            with self.subTest(dataset=name):
                root, config = download.read_config(project / f"configs/datasets/{name}.toml")
                source = root / config["reviews"]["path"]
                if not source.is_file():
                    self.skipTest(f"Нет локального файла {source}")
                with source.open("rb") as stream:
                    lines = list(islice(stream, 20_000))
                with tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary)
                    raw = root / "reviews.jsonl"
                    raw.write_bytes(b"".join(lines))
                    config["reviews"] = {
                        "path": raw.name,
                        "url": source.as_uri(),
                        "size": raw.stat().st_size,
                        "sha256": sha256(raw),
                    }
                    folder = transform.prepare_data(root, config, raw)
                    self.check_output(folder, lines, config["preparation"])

    def check_output(self, folder, lines, rules):
        validation_start = int(rules["validation_start"].timestamp() * 1000)
        test_start = int(rules["test_start"].timestamp() * 1000)
        history = {}
        targets = {"validation": set(), "test": set()}
        for line in lines:
            review = json.loads(line)
            user, item = review["user_id"], review["parent_asin"]
            timestamp, rating = review["timestamp"], review["rating"]
            if not user or not item or timestamp is None or rating is None or not 1 <= rating <= 5:
                continue
            pair = (user, item)
            positive = rating >= rules["min_rating"]
            if timestamp < validation_start:
                history[pair] = history.get(pair, False) or positive
            elif positive:
                period = "validation" if timestamp < test_start else "test"
                targets[period].add(pair)

        users = sorted({user for user, _ in history})
        items = sorted({item for _, item in history})
        user_ids = {user: idx for idx, user in enumerate(users)}
        item_ids = {item: idx for idx, item in enumerate(items)}
        self.assertEqual(pl.read_parquet(folder / "users.parquet")["user_id"].to_list(), users)
        self.assertEqual(pl.read_parquet(folder / "items.parquet")["item_id"].to_list(), items)

        expected = {(user_ids[u], item_ids[i]) for (u, i), positive in history.items() if positive}
        user_items = load_npz(folder / "user_items.npz")
        item_users = load_npz(folder / "item_users.npz")
        self.assertEqual(set(zip(*user_items.nonzero())), expected)
        self.assertEqual((user_items.T != item_users).nnz, 0)
        np.testing.assert_array_equal(np.load(folder / "item_counts.npy"), np.diff(item_users.indptr))

        manifest = json.loads((folder / "manifest.json").read_text())
        for period, pairs in targets.items():
            eligible = {(user_ids[u], item_ids[i]) for u, i in pairs - history.keys()
                        if u in user_ids and i in item_ids}
            self.assertEqual(set(pl.read_parquet(folder / f"{period}.parquet").rows()), eligible)
            self.assertEqual(manifest["stats"]["coverage"][period], {
                "positive_pairs": len(pairs), "eligible_pairs": len(eligible),
            })
