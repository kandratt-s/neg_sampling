import json
import sys
import tempfile
import tomllib
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import patch

from scripts import generate_dataset_configs as generator


REPO = "McAuley-Lab/Amazon-Reviews-2023"
DATASET_URL = f"https://huggingface.co/datasets/{REPO}"
API = f"https://huggingface.co/api/datasets/{REPO}"
COMMIT = "2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e"
TREE = f"{API}/tree/{COMMIT}"


def entry(path, size, digest):
    return {"type": "file", "path": path, "size": size, "lfs": {"oid": digest}}


class GenerateDatasetConfigsTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.output = root / "configs/datasets"
        self.data_root = root / "Amazon-Reviews-2023"
        self.responses = {
            f"{API}/revision/main": {"sha": COMMIT},
            f"{API}/revision/{COMMIT}": {"sha": COMMIT},
            f"{TREE}/raw/review_categories": [
                entry("raw/review_categories/Books.jsonl", 31, "a" * 64),
                entry("raw/review_categories/Beauty_and_Personal_Care.jsonl", 32, "b" * 64),
                entry("raw/review_categories/Toys_and_Games.jsonl", 33, "c" * 64),
                entry("raw/review_categories/Reviews_Only.jsonl", 34, "d" * 64),
            ],
            f"{TREE}/raw/meta_categories": [
                entry("raw/meta_categories/meta_Books.jsonl", 11, "e" * 64),
                entry("raw/meta_categories/meta_Beauty_and_Personal_Care.jsonl", 12, "f" * 64),
                entry("raw/meta_categories/meta_Toys_and_Games.jsonl", 13, "1" * 64),
            ],
        }
        request = patch.object(generator, "urlopen", side_effect=self.api_response)
        self.request = request.start()
        self.addCleanup(request.stop)

    def api_response(self, url, *, timeout):
        return BytesIO(json.dumps(self.responses[url]).encode())

    def run_generator(self, url=DATASET_URL, *options):
        arguments = [
            "generate_dataset_configs.py", url,
            "--output-dir", str(self.output), "--data-root", str(self.data_root),
            *options,
        ]
        with patch.object(sys, "argv", arguments), redirect_stdout(StringIO()):
            generator.main()

    def test_selected_categories_generate_pinned_toml(self):
        self.run_generator(DATASET_URL, "--category", "beauty", "Toys_and_Games", "toys")

        self.assertEqual(sorted(p.name for p in self.output.glob("*.toml")), ["beauty.toml", "toys.toml"])
        config = tomllib.loads((self.output / "beauty.toml").read_text())
        self.assertEqual((self.output / config["root"]).resolve(), self.data_root)
        self.assertEqual(config["preparation"], {
            "min_rating": 4,
            "validation_start": datetime(2022, 1, 1, tzinfo=timezone.utc),
            "test_start": datetime(2023, 1, 1, tzinfo=timezone.utc),
        })
        for section, path, size, digest in (
            ("reviews", "raw/review_categories/Beauty_and_Personal_Care.jsonl", 32, "b" * 64),
            ("meta", "raw/meta_categories/meta_Beauty_and_Personal_Care.jsonl", 12, "f" * 64),
        ):
            self.assertEqual(config[section], {
                "path": path, "size": size, "sha256": digest,
                "url": f"{DATASET_URL}/resolve/{COMMIT}/{path}",
            })
        self.assertEqual([call.args[0] for call in self.request.call_args_list], [
            f"{API}/revision/main", f"{TREE}/raw/review_categories", f"{TREE}/raw/meta_categories",
        ])

    def test_file_link_selects_its_category(self):
        for path in (
            "raw/review_categories/Toys_and_Games.jsonl",
            "raw/meta_categories/meta_Toys_and_Games.jsonl",
        ):
            with self.subTest(path=path):
                self.run_generator(f"{DATASET_URL}/blob/{COMMIT}/{path}")
                self.assertEqual([p.name for p in self.output.glob("*.toml")], ["toys.toml"])
                output = self.output / "toys.toml"
                config = tomllib.loads(output.read_text())
                self.assertIn(f"/resolve/{COMMIT}/", config["reviews"]["url"])
                self.assertEqual(config["meta"]["path"], "raw/meta_categories/meta_Toys_and_Games.jsonl")
                output.unlink()
        self.assertEqual(self.request.call_args_list[0].args[0], f"{API}/revision/{COMMIT}")

    def test_all_pairs_preserve_existing_config(self):
        self.output.mkdir(parents=True)
        existing = self.output / "books.toml"
        contents = b'# local settings\nroot = "."\n'
        existing.write_bytes(contents)

        self.run_generator()

        self.assertEqual(sorted(p.name for p in self.output.glob("*.toml")),
                         ["beauty.toml", "books.toml", "toys.toml"])
        self.assertEqual(existing.read_bytes(), contents)

    def test_missing_metadata_rejects_selection(self):
        with self.assertRaisesRegex(ValueError, "Reviews_Only"):
            generator.generate_configs(DATASET_URL, ["books", "Reviews_Only"], self.output)
        self.assertFalse(self.output.exists())

    def test_missing_checksum_rejects_generation(self):
        self.responses[f"{TREE}/raw/meta_categories"][0]["lfs"] = None
        with self.assertRaisesRegex(ValueError, "SHA-256.*meta_Books"):
            generator.generate_configs(DATASET_URL, ["beauty", "books"], self.output)
        self.assertFalse(self.output.exists())
