import math
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from pipeline import evaluate, split, train
from pipeline.tools.artifacts import latest
from pipeline.tools.configs import load_dataset
from pipeline.tools.files import read_json, write_json
from pipeline.tools.model_inputs import ItemIndices
from test_pipeline import CUTOFF, SCHEMA, VALIDATION, write_config


class TrainingEvaluationTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.enterContext(redirect_stdout(StringIO()))
        self.root = Path(temporary.name)
        dataset = write_config(self.root / "sample.toml", self.root / "data", {})
        events = self.root / "events.parquet"
        rows = [
            ("u", "a", 5), ("u", "d", 1), ("v", "a", 5), ("v", "b", 5),
            ("v", "c", 5), ("w", "c", 5), ("w", "e", 5), ("inactive", "e", 1),
        ]
        validation = [
            ("u", "b", 5), ("u", "b", 4), ("u", "e", 5), ("u", "d", 5),
            ("u", "unknown", 5), ("stranger", "b", 5), ("inactive", "a", 5),
            ("v", "f", 5), ("v", "e", 2),
        ]
        test = [("u", "f", 5), ("u", "test-only", 5), ("u", "e", 5)]
        events_rows = [(*row, timestamp) for part, timestamp in [
            (rows, VALIDATION - 1), (validation, VALIDATION), (test, CUTOFF)
        ] for row in part]
        pl.DataFrame(events_rows, schema=SCHEMA, orient="row").write_parquet(events)
        self.holdout = split.split(events, dataset=dataset, publish=True)

    def test_all_models_save_load_and_use_common_ranking(self) -> None:
        self.holdout.test.unlink()
        for name, stage in train.MODEL_STAGES.items():
            with self.subTest(model=name):
                prepared = stage.prepare(self.holdout)
                overrides = {"factors": 4, "iterations": 2} if name == "als" else {}
                saved = train.train(prepared, dataset=self.holdout.dataset, model=name, **overrides)
                with np.load(saved, allow_pickle=False) as arrays:
                    if name == "als":
                        self.assertEqual(arrays["user_factors"].shape, (4, 4))
                        self.assertEqual(arrays["item_factors"].shape, (5, 4))
                    if name == "item_knn":
                        graph = csr_matrix((arrays["data"], arrays["indices"], arrays["indptr"]), shape=(5, 5))
                        np.testing.assert_array_equal(graph.diagonal(), np.zeros(5))
                        self.assertAlmostEqual(graph[0, 1], 1 / math.sqrt(2))
                        self.assertAlmostEqual(graph[0, 2], 0.5)

                copied = self.root / f"{name}.npz"
                shutil.copyfile(saved, copied)
                shutil.rmtree(prepared.data.parent)
                with patch.object(stage, "fit", side_effect=AssertionError("модель уже обучена")):
                    result = evaluate.evaluate(copied, self.holdout, ks=(1, 2, 10))
                    self.assertEqual(evaluate.evaluate(copied, self.holdout, ks=(10, 2, 1)), result)
                report = read_json(result)
                self.assertEqual(report["positive_pairs_in_holdout"], 7)
                self.assertEqual(report["eligible_positive_pairs"], 2)
                self.assertEqual(report["users_evaluated"], 1)
                self.assertEqual(report["metrics"]["Recall@10"], 1.0)
                if name == "popularity":
                    self.assertEqual(report["metrics"]["Recall@1"], 0.0)
                    self.assertEqual(report["metrics"]["Recall@2"], 0.5)
                    self.assertAlmostEqual(report["metrics"]["NDCG@2"], 1 / (1 + math.log2(3)))
                if name == "item_knn":
                    self.assertEqual(report["metrics"]["Recall@1"], 0.5)

    def test_test_requires_refit_and_uses_validation_in_catalog_and_history(self) -> None:
        stage = train.MODEL_STAGES["popularity"]
        early = stage.prepare(self.holdout, publish=True)
        early_model = train.train(early, dataset=self.holdout.dataset, model="popularity", publish=True)
        with self.assertRaisesRegex(ValueError, "train_validation"):
            evaluate.evaluate(early_model, self.holdout, partition="test")

        final = stage.prepare(self.holdout, partition="test", publish=True)
        self.assertIn("f", pl.read_parquet(final.items)["item_id"].to_list())
        self.assertNotIn("test-only", pl.read_parquet(final.items)["item_id"].to_list())
        final_model = train.train(final, dataset=self.holdout.dataset, model="popularity", partition="test")
        report = read_json(evaluate.evaluate(final_model, self.holdout, partition="test", ks=(10,)))
        self.assertEqual(report["positive_pairs_in_holdout"], 3)
        self.assertEqual(report["eligible_positive_pairs"], 1)
        self.assertEqual(report["metrics"]["Recall@10"], 1.0)
        self.assertAlmostEqual(report["metrics"]["NDCG@10"], 1 / math.log2(3))
        with self.assertRaisesRegex(ValueError, "другом разбиении"):
            changed = split.split(self.root / "events.parquet", dataset=self.holdout.dataset,
                                  validation_start=VALIDATION - 1, test_start=CUTOFF)
            evaluate.evaluate(early_model, changed)

    def test_coverage_counts_each_recommended_item_once(self) -> None:
        history = pl.DataFrame({"user_idx": [0, 1], "item_idx": [0, 0], "positive": [True, True]})
        relevant = pl.DataFrame({"user_idx": [0, 1], "item_idx": [1, 1]})
        scores = np.array([[0, 2, 1, 3], [0, 1, 2, 3]])

        def score(user: int | np.integer[Any], history: ItemIndices, candidates: ItemIndices) -> NDArray[Any]:
            return scores[user, candidates]

        users, metrics = evaluate.ranking_metrics(score, (2, 4), history, relevant, (1, 2, 10), 100, 42,
                                                   report=Mock(label="test", enabled=False))
        self.assertEqual(users, 2)
        self.assertEqual([metrics[f"Coverage@{k}"] for k in (1, 2, 10)], [0.25, 0.75, 0.75])

    def test_plot_metrics_uses_one_panel_per_dataset_and_model(self) -> None:
        from matplotlib import pyplot as plt

        sample = self.holdout.dataset
        other = load_dataset(write_config(self.root / "other.toml", self.root / "other", {}))
        path = latest(sample.root / "runs/als/train", sample.name) / "metrics.json"
        path.parent.mkdir(parents=True)
        write_json(path, {"k": [10, 20], "metrics": {
            "Recall@10": 0.2, "Recall@20": 0.4, "NDCG@10": 0.1, "NDCG@20": 0.3,
            "Coverage@10": 0.15, "Coverage@20": 0.25,
        }})
        with patch.object(plt, "show") as show:
            ax = evaluate.plot_model_metrics(sample, "als")
            self.addCleanup(plt.close, ax.figure)
            self.assertEqual([line.get_label() for line in ax.lines], ["Recall@K", "NDCG@K", "Coverage@K"])
            np.testing.assert_array_equal(ax.lines[2].get_xdata(), [10, 20])
            np.testing.assert_array_equal(ax.lines[2].get_ydata(), [0.15, 0.25])
            with patch.object(evaluate, "select_datasets", return_value=[sample, other]):
                fig = evaluate.plot_metrics()
            self.addCleanup(plt.close, fig)
            self.assertEqual(show.call_count, 2)

        self.assertEqual(len(fig.axes), 2 * len(train.MODEL_STAGES))
        self.assertEqual([ax.get_title() for ax in fig.axes[:3]], list(train.MODEL_STAGES))
        self.assertEqual([ax.get_ylabel() for ax in fig.axes[::3]], ["sample", "other"])
        self.assertEqual(len(fig.axes[0].lines), 3)
        self.assertEqual(fig.axes[1].texts[0].get_text(), "Нет отчёта")

    def test_sampling_without_replacement_keeps_truth_and_excludes_history(self) -> None:
        seen, truth = np.array([0, 2, 4]), np.array([5, 8])
        expected = np.array([1, 3, 5, 6, 7, 8, 9])
        all_candidates = evaluate.sample_candidates(np.random.default_rng(42), 10, seen, truth, 100)
        np.testing.assert_array_equal(all_candidates, expected)
        first = evaluate.sample_candidates(np.random.default_rng(42), 10, seen, truth, 2)
        again = evaluate.sample_candidates(np.random.default_rng(42), 10, seen, truth, 2)
        np.testing.assert_array_equal(first, again)
        self.assertEqual(np.intersect1d(first, seen).size, 0)
        self.assertEqual(np.intersect1d(first, truth).size, 2)
        self.assertEqual(np.unique(first).size, 4)
