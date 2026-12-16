import json
import tempfile
import unittest
from pathlib import Path

import polars as pl
from matplotlib import pyplot as plt

from pipeline.evaluate import EvaluationReport
from pipeline.plots import plot_metrics


def report(dataset, model, base):
    metrics = {f"{name}@{k}": base + i / 10 + k / 1000
               for i, name in enumerate(("NDCG", "Recall", "Coverage")) for k in (10, 3, 30)}
    data = {"dataset": dataset, "model": model, "partition": "test", "metrics": metrics,
            "groups": {"cold": {"metrics": dict.fromkeys(metrics)}}}
    return EvaluationReport(data, pl.DataFrame())


class PlotMetricsTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(plt.close, "all")
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.results = {
            dataset: {name: report(dataset, name, i / 10 + j / 100)
                      for j, name in enumerate(("als", "item_knn", "popularity"))}
            for i, dataset in enumerate(("beauty", "books", "toys"))
        }

    def test_grid_matches_test_reports_from_memory_and_jsonl(self):
        for dataset, models in self.results.items():
            folder = self.root / dataset
            folder.mkdir()
            rows = [{"partition": "validation"}, *(r.data for r in models.values())]
            (folder / "metrics.jsonl").write_text("\n".join(map(json.dumps, rows)))

        for source in (self.results, self.root):
            fig = plot_metrics(source)
            self.assertEqual(len(fig.axes), 9)
            self.assertEqual([ax.get_title() for ax in fig.axes[:3]], ["Beauty", "Books", "Toys"])
            self.assertEqual([text.get_text() for text in fig.legends[0].texts], ["ALS", "Item-KNN", "POP"])
            for i, metric in enumerate(("NDCG", "Recall", "Coverage")):
                row = fig.axes[3*i:3*i+3]
                self.assertEqual(row[0].get_ylabel(), f"{metric}@K")
                for ax, models in zip(row, self.results.values()):
                    self.assertEqual(ax.get_ylim(), row[0].get_ylim())
                    self.assertEqual(len(ax.lines), 3)
                    self.assertEqual(list(ax.get_xticks()), [3, 10, 30])
                    self.assertTrue(any(line.get_visible() for line in ax.get_ygridlines()))
                    for line, result in zip(ax.lines, models.values()):
                        self.assertEqual(line.get_marker(), "o")
                        self.assertEqual(list(line.get_xdata()), [3, 10, 30])
                        expected = [result.data["metrics"][f"{metric}@{k}"] for k in (3, 10, 30)]
                        self.assertEqual(list(line.get_ydata()), expected)

        cold = plot_metrics(self.root / "beauty/metrics.jsonl", group="cold")
        self.assertEqual(len(cold.axes), 3)
        self.assertTrue(all(not ax.lines and ax.texts[0].get_text() == "Нет данных" for ax in cold.axes))

    def test_missing_and_incompatible_measurements(self):
        with self.assertRaises(FileNotFoundError):
            plot_metrics(self.root)
        with self.assertRaisesRegex(ValueError, "K=5"):
            plot_metrics(self.results, k=5)
        self.results["beauty"]["als"].data["test_start"] = 1
        with self.assertRaisesRegex(ValueError, "несопоставимые"):
            plot_metrics(self.results)

    def test_highlight_preserves_all_points_and_creates_no_files(self):
        fig = plot_metrics(self.results["beauty"], k=10)
        self.assertEqual(len(fig.axes), 3)
        self.assertEqual(fig.axes[0].get_title(), "Beauty")
        self.assertEqual(list(fig.axes[0].lines[0].get_xdata()), [3, 10, 30])
        self.assertTrue(all(len(ax.patches) == 1 for ax in fig.axes))
        self.assertFalse(list(self.root.iterdir()))
