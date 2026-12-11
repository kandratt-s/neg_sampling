import unittest

from main import DATASETS
from pipeline import train
from pipeline.datasets import BooksDataset, DatasetInterface
from pipeline.models import ALS, MODELS


class ResearchApiTest(unittest.TestCase):
    def test_dataset_defaults_are_independent(self):
        for dataset in DATASETS:
            self.assertIsInstance(dataset, DatasetInterface)
        first, second = BooksDataset(), BooksDataset()
        first.training["als"] = {"factors": 32}
        first.tuning["item_knn"] = ({"neighbors": 15},)
        self.assertEqual(train.training_params("als", first, {})["factors"], 32)
        self.assertEqual(train.training_params("als", first, {"factors": 96})["factors"], 96)
        self.assertEqual(train.training_params("als", second, {})["factors"], ALS().factors)
        self.assertEqual(second.tuning, {})

    def test_model_registry_and_invalid_settings(self):
        self.assertEqual(set(MODELS), {"als", "item_knn", "popularity"})
        for invalid in ({"factors": 0}, {"factors": True}, {"alpha": float("nan")}, {"unknown": 10}):
            with self.assertRaises(ValueError):
                train.training_params("als", BooksDataset(), invalid)
