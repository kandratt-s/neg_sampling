import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

from pipeline import evaluate, split, train
from pipeline.metrics import ranking_metrics, user_metrics
from pipeline.models import ALS, MODELS, ItemKNN, ModelInterface, Popularity
from pipeline.ranking import RankingData, _batch_plan, dense_top, rank_users, row_items
from pipeline.tools.progress import Progress
from pipeline.tools.model_inputs import prepare_fold
from test_pipeline import CUTOFF, SCHEMA, VALIDATION, fixture_dataset


class TrainingEvaluationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        dataset = fixture_dataset("sample", self.root / "data")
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
        events = pl.DataFrame(events_rows, schema=SCHEMA, orient="row")
        self.parts = split.split(events, dataset, dataset.folder)
        self.fold = prepare_fold(self.parts, "validation")

    def test_all_users_and_entire_unseen_catalog(self):
        for name in MODELS:
            with self.subTest(model=name):
                fitted = train.train(name, self.fold)
                self.assertIsInstance(fitted.model, ModelInterface)
                result = evaluate.evaluate(fitted, self.fold, ks=(1, 2, 10))
                report = result.data
                self.assertEqual(report["positive_pairs_in_holdout"], 7)
                self.assertEqual(report["eligible_positive_pairs"], 4)
                self.assertEqual(report["users_evaluated"], 4)
                self.assertEqual(report["metrics"]["Recall@10"], 0.75)
                self.assertEqual(report["groups"]["cold"]["users"], 2)
                self.assertEqual(report["groups"]["no_target"]["users"], 1)
                for row, top in enumerate(result.users["top"].to_list()):
                    seen = row_items(self.fold.ranking.seen, row)
                    self.assertEqual(set(top), set(range(5)) - set(seen))
                    self.assertEqual(len(top), len(set(top)))
                if name == "popularity":
                    self.assertEqual(report["metrics"]["Recall@1"], 0.25)
                    self.assertEqual(report["metrics"]["Recall@2"], 0.375)
                    self.assertAlmostEqual(report["metrics"]["NDCG@2"], (1 + 1 / (1 + math.log2(3))) / 4)
                if name == "item_knn":
                    self.assertEqual(report["metrics"]["Recall@1"], 0.375)
                    graph = fitted.model.graph
                    np.testing.assert_array_equal(graph.diagonal(), np.zeros(5))
                    self.assertAlmostEqual(graph[0, 1], 1 / math.sqrt(2))
                    self.assertAlmostEqual(graph[0, 2], 0.5)

    def test_uniform_top_lengths_keep_list_type(self):
        fitted = train.train("popularity", self.fold)
        top = evaluate.evaluate(fitted, self.fold, ks=(1,)).users["top"]
        self.assertEqual(top.dtype, pl.List(pl.Int32))
        self.assertEqual(top.list.len().to_list(), [1, 1, 1, 1])

    def test_final_refit_excludes_test_items_but_includes_validation_history(self):
        final = prepare_fold(self.parts, "test")
        self.assertIn("f", final.axes["item"]["item_id"].to_list())
        self.assertNotIn("test-only", final.axes["item"]["item_id"].to_list())
        final_model = train.train("popularity", final)
        report = evaluate.evaluate(final_model, final, ks=(10,)).data
        self.assertEqual(report["positive_pairs_in_holdout"], 3)
        self.assertEqual(report["eligible_positive_pairs"], 1)
        self.assertEqual(report["metrics"]["Recall@10"], 1.0)
        self.assertAlmostEqual(report["metrics"]["NDCG@10"], 1 / math.log2(3))
        with self.assertRaises(ValueError):
            train.select_params("popularity", final)
        early = train.train("popularity", self.fold)
        with self.assertRaises(ValueError):
            evaluate.evaluate(early, final)
        with self.assertRaises(ValueError):
            early.save(self.root)

    def test_reloaded_models_reproduce_metrics_and_top_without_fit(self):
        dataset = self.parts.dataset
        final = prepare_fold(self.parts, "test")
        reloaded_fold = prepare_fold(split.read_split(dataset), "test")
        for name, cls in MODELS.items():
            with self.subTest(model=name):
                fitted = train.train(name, final)
                fitted.save(dataset.folder)
                path = dataset.folder / f"{name}.npz"
                original = evaluate.evaluate(fitted, final)
                with patch.object(cls, "fit", side_effect=AssertionError):
                    restored = train.read_model(path, dataset)
                    result = evaluate.evaluate(restored, reloaded_fold)
                self.assertEqual(original.data["metrics"], result.data["metrics"])
                self.assertTrue(original.users.equals(result.users))
                with self.assertRaises(ValueError):
                    train.read_model(path, replace(dataset, min_rating=5))
                wrong_shape = replace(final.ranking, shape=(0, 100))
                with self.assertRaises(ValueError):
                    evaluate.evaluate(restored, replace(final, ranking=wrong_shape))

    def test_incompatible_split_and_invalid_model(self):
        dataset = self.parts.dataset
        for changes in (dict(core_n=2), dict(min_rating=5)):
            with self.assertRaises(ValueError):
                split.read_split(replace(dataset, **changes))
        with self.assertRaises(ValueError):
            prepare_fold(self.parts, "invalid")
        with self.assertRaises(ValueError):
            train.train("other", self.fold)
        path = self.root / "other.npz"
        np.savez(path, metadata='{"model": "other"}')
        with self.assertRaises(ValueError):
            train.read_model(path, dataset)

    def test_dataset_candidates_replace_defaults_for_one_model(self):
        dataset = replace(self.fold.dataset, tuning={"item_knn": ({"neighbors": 7},)})
        scores = [Mock(ndcg=np.array([[score]])) for score in (0.2, 0.6)]
        with patch.object(train, "ranking_metrics", side_effect=scores) as scored:
            chosen = train.tune(replace(self.parts, dataset=dataset), ("item_knn",))
        self.assertEqual(scored.call_count, 2)
        self.assertEqual(chosen["item_knn"]["neighbors"], 7)

    def test_als_search_carries_winner_to_next_stage_and_final_fit(self):
        tried = []

        def score(rank, data, ks, **options):
            self.assertIs(data, self.fold.ranking)
            self.assertEqual(tuple(ks), (10,))
            model = rank.__self__
            tried.append((model.alpha, model.factors, model.regularization, model.iterations))
            self.assertEqual(model.num_threads, 4)
            score = sum((model.alpha == 20, model.factors == 16,
                         model.regularization == 0.001, model.iterations == 20)) / 4
            return Mock(ndcg=np.array([[score]]))

        with patch.object(train, "ranking_metrics", side_effect=score):
            best = train.select_params("als", self.fold)
        self.assertEqual(tried, [
            *((alpha, 64, 0.01, 10) for alpha in (1, 5, 10, 20, 40, 100)),
            *((20, factors, 0.01, 10) for factors in (16, 32)),
            *((20, 16, reg, 10) for reg in (0.001, 0.1, 1.0)),
            (20, 16, 0.001, 20), (20, 16, 0.001, 30),
        ])
        fitted = train.train("als", prepare_fold(self.parts, "test"), **best)
        model = fitted.model
        self.assertEqual((model.alpha, model.factors, model.regularization, model.iterations),
                         (20, 16, 0.001, 20))

    def test_custom_als_variants_are_independent_and_deduplicated(self):
        dataset = replace(self.parts.dataset, training={"als": {"alpha": 5.0}}, tuning={
            "als": ({"alpha": 5}, {"alpha": 10}, {"alpha": 10}, {"factors": 32}),
        })
        scores = [Mock(ndcg=np.array([[score]])) for score in (0.1, 0.5, 0.8)]
        with patch.object(train, "ranking_metrics", side_effect=scores) as scored:
            chosen = train.tune(replace(self.parts, dataset=dataset), ("als",))["als"]
        self.assertEqual(scored.call_count, 3)
        self.assertEqual((chosen["alpha"], chosen["factors"]), (5, 32))

    def test_als_keeps_previous_stage_winner_on_ties(self):
        scores = [Mock(ndcg=np.array([[score]])) for score in [0.1] + [0.8] * 12]
        with patch.object(train, "ranking_metrics", side_effect=scores):
            best = train.select_params("als", self.fold)
        self.assertEqual(best, train.training_params("als", self.fold.dataset, {"alpha": 5.0}))

    def test_tuning_skips_fold_for_empty_validation_or_single_options(self):
        empty = replace(self.parts, validation=self.parts.validation.clear())
        with patch.object(train, "prepare_fold", side_effect=AssertionError):
            self.assertEqual(train.tune(self.parts, ["popularity"]), {"popularity": {}})
            params = train.tune(empty, ["item_knn"])
            self.assertEqual(params["item_knn"]["neighbors"], ItemKNN().neighbors)

    def test_tuning_skips_fit_when_there_is_no_choice(self):
        no_goals = replace(self.fold.ranking, relevant=csr_matrix(self.fold.ranking.relevant.shape))
        with (patch.object(Popularity, "prepare", side_effect=AssertionError),
              patch.object(ItemKNN, "prepare", side_effect=AssertionError)):
            self.assertEqual(train.select_params("popularity", self.fold), {})
            params = train.select_params("item_knn", replace(self.fold, ranking=no_goals))
            self.assertEqual(params["neighbors"], ItemKNN().neighbors)

    def test_tuning_uses_ndcg_then_first_candidate_on_tie(self):
        scores = iter((0.2, 0.8, 0.8))

        def rank(_ranker, data, ks, **_options):
            self.assertEqual(tuple(ks), (10,))
            self.assertIs(data, self.fold.ranking)
            score = next(scores)
            return Mock(ndcg=np.array([[score]]), recall=np.array([[1-score]]))

        with (patch.object(train, "ranking_metrics", side_effect=rank) as scored,
              patch.object(ItemKNN, "prepare", wraps=ItemKNN.prepare) as prepare,
              patch.object(np, "savez", side_effect=AssertionError)):
            chosen = train.select_params("item_knn", self.fold)
        prepare.assert_called_once()
        self.assertEqual(scored.call_count, 3)
        self.assertEqual(chosen["neighbors"], 10)
        final = prepare_fold(self.parts, "test")
        self.assertEqual(train.train("item_knn", final, **chosen).model.neighbors, 10)

    def test_no_future_information_in_inputs(self):
        extra = pl.DataFrame([("new", "unknown", 5, CUTOFF)], schema=SCHEMA, orient="row")
        future = replace(self.parts, test=extra, validation=extra.with_columns(pl.lit(VALIDATION).alias("timestamp")))
        for name, model in MODELS.items():
            first = model.prepare(self.fold)
            second = model.prepare(prepare_fold(future, "validation"))
            if name == "popularity":
                np.testing.assert_array_equal(first, second)
            else:
                self.assertEqual((first != second).nnz, 0)

    def test_global_core_is_not_reapplied_to_history(self):
        dataset = replace(self.parts.dataset, core_n=2)
        rows = [("u", "a", 5, 1), ("v", "b", 1, 1), ("u", "b", 5, 2), ("v", "a", 5, 3)]
        parts = split.split(pl.DataFrame(rows, schema=SCHEMA, orient="row"), dataset, self.root)
        early, final = (prepare_fold(parts, part) for part in ("validation", "test"))
        self.assertEqual(early.axes["item"]["item_id"].to_list(), ["a", "b"])
        self.assertEqual(Popularity.prepare(early).tolist(), [1, 0])
        self.assertEqual(Popularity.prepare(final).tolist(), [1, 1])
        fitted = train.train("popularity", final)
        for key in ("validation_start", "test_start", "split_method"):
            with self.assertRaises(ValueError):
                fitted.check_fold(replace(final, settings=final.settings | {key: -1}))

    def test_exact_top_breaks_ties_by_item_id(self) -> None:
        scores = np.array([0, 10, -1, 0, 1, 0], dtype=float)
        np.testing.assert_array_equal(dense_top(scores, np.array([1, 3]), 2), [4, 0])


class MetricsTest(unittest.TestCase):
    def test_als_batch_size_and_thread_limits(self):
        self.assertEqual(ALS().num_threads, 4)
        self.assertEqual(ALS.RANKING_THREADS, 8)
        with patch("pipeline.ranking.os.sched_getaffinity", return_value=set(range(12))):
            for size in (150_353, 195_791, 435_691, 465_557):
                self.assertEqual(_batch_plan(1000, size, True, ALS.RANKING_THREADS), (32, 8))
            self.assertEqual(_batch_plan(33, 435_691, True, 8), (32, 2))
            batch, _ = _batch_plan(1000, 1_000_000, True, 8)
            self.assertLessEqual(batch * 1_000_000 * 4, 64 << 20)
        with patch("pipeline.ranking.os.sched_getaffinity", return_value={0, 1}):
            self.assertEqual(_batch_plan(1000, 465_557, True, 8), (32, 2))

    def test_als_item_layout_after_fit_and_legacy_load(self):
        for matrix in (csr_matrix((3, 5)), csr_matrix(np.eye(3)), csr_matrix(np.eye(3, 5))):
            fitted = ALS(factors=16, iterations=2).fit(matrix)
            self.assertTrue(fitted.item_factors.T.flags.c_contiguous)
            legacy = fitted.item_factors.copy(order="C")
            restored = ALS(factors=16)
            restored.load_state_dict({"user_factors": fitted.user_factors, "item_factors": legacy})
            self.assertTrue(restored.item_factors.T.flags.c_contiguous)
            np.testing.assert_array_equal(restored.item_factors, legacy)

    def test_parallel_batches_preserve_row_order(self):
        n = 701
        empty = csr_matrix((n, 100_000))
        users = np.arange(n)
        data = RankingData(empty.shape, users, empty, empty, empty, 0)

        def rank(batch, seen, positive, k):
            return [np.array([user]) for user in batch]

        with patch("pipeline.ranking.os.sched_getaffinity", return_value={0, 1}):
            top, _ = rank_users(rank, data, 2, Progress("test"), dense=True)
        np.testing.assert_array_equal(top[:, 0], users)
        np.testing.assert_array_equal(top[:, 1], -1)

    def test_dense_block_cutoff_matches_full_sort_with_ties_and_partial_block(self):
        rng = np.random.default_rng(42)
        for size in (8192, 32_831, 100_000):
            for k in (1, 10, 30):
                scores = rng.integers(-5, 6, size=size).astype(np.float32)
                scores[-1] = 50
                scores[2] = 100
                # В последнем блоке есть победитель, а на границе топа много ничьих.
                for seen in (np.array([2]), np.arange(size - 3)):
                    expected = np.argsort(-scores, kind="stable")
                    expected = expected[~np.isin(expected, seen)][:k]
                    np.testing.assert_array_equal(dense_top(scores.copy(), seen, k), expected)
        scores = np.zeros(32_831, dtype=np.float32)
        np.testing.assert_array_equal(dense_top(scores, np.arange(20), 30), np.arange(20, 50))

    def test_parallel_knn_matches_full_sort_with_history_and_cold_users(self):
        rng = np.random.default_rng(42)
        n, size, k = 3201, 37, 10
        graph = rng.integers(0, 3, size=(size, size)).astype(float)
        np.fill_diagonal(graph, 0)
        model = ItemKNN()
        model.graph = csr_matrix(graph)
        history = rng.random((n, size)) < 0.25
        history[0] = True
        history[1] = False
        positive = history & (rng.random((n, size)) < 0.3)
        seen = csr_matrix(history)
        data = RankingData(seen.shape, np.arange(n), seen, csr_matrix(positive), seen, 0)
        with patch("pipeline.ranking.os.sched_getaffinity", return_value={0, 1}):
            top, tied = rank_users(model.rank, data, k, Progress("test"), workers=model.RANKING_THREADS)
        for row, scores in enumerate(positive @ graph):
            candidates = np.flatnonzero(~history[row])
            ranked = candidates[np.argsort(-scores[candidates], kind="stable")[:k]]
            np.testing.assert_array_equal(top[row][top[row] >= 0], ranked)
            self.assertEqual(tied[row], len(set(scores[candidates])) == 1)

    def test_popularity_matches_full_sort_with_exclusions_and_ties(self):
        rng = np.random.default_rng(42)
        counts = rng.integers(0, 4, size=17)
        history = rng.random((100, len(counts))) < 0.6
        history[0] = False
        history[1] = True
        seen = csr_matrix(history)
        model = Popularity().fit(counts)
        tops = model.rank(np.arange(len(history)), seen, seen, 5)
        for row, excluded in enumerate(history):
            candidates = sorted(np.flatnonzero(~excluded), key=lambda item: -counts[item])
            self.assertEqual(tops[row].tolist(), candidates[:5])
            self.assertEqual(tops.index_only[row], len(set(counts[candidates])) == 1)

    def test_padding_does_not_match_the_last_item(self):
        top = np.array([[0, -1], [1, -1]])
        relevant = csr_matrix([[0, 1], [0, 1]])
        recall, ndcg = user_metrics(top, relevant, (1, 2))
        np.testing.assert_array_equal(recall, [[0, 0], [1, 1]])
        np.testing.assert_array_equal(ndcg, recall)

    def test_short_tops_and_missing_targets(self):
        top = np.array([[2, 1, -1], [1, 2, 0], [-1, -1, -1]])
        relevant = csr_matrix([[0, 1, 0], [1, 0, 1], [0, 0, 0]])
        recall, ndcg = user_metrics(top, relevant, (1, 2, 10))
        second = 1 / math.log2(3)
        np.testing.assert_allclose(recall, [[0, 1, 1], [0, 0.5, 1], [0, 0, 0]])
        np.testing.assert_allclose(ndcg, [
            [0, second, second],
            [0, second / (1 + second), (second + 0.5) / (1 + second)],
            [0, 0, 0],
        ])

    def test_coverage_counts_each_recommended_item_once(self) -> None:
        history = csr_matrix([[1, 0, 0, 0], [1, 0, 0, 0]])
        relevant = csr_matrix([[0, 1, 0, 0], [0, 1, 0, 0]])
        data = RankingData((2, 4), np.array([0, 1]), history, history, relevant, 2)
        scores = np.array([[0, 2, 1, 3], [0, 1, 2, 3]])

        def rank(users, seen, _positive, k):
            return [dense_top(scores[user].astype(float), row_items(seen, row), k) for row, user in enumerate(users)]

        result = ranking_metrics(rank, data, (1, 2, 10), report=Progress("test"))
        metrics = result.summary(np.ones(2, dtype=bool))["metrics"]
        self.assertEqual([metrics[f"Coverage@{k}"] for k in (1, 2, 10)], [0.25, 0.75, 0.75])
