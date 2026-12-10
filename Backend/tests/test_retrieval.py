"""Tests for src/retrieval.py (Part D, Baton 7.1-7.2). CPU only, nothing downloaded.

Run from the Backend/ folder:  python -m unittest discover -s tests -v
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from src.abstain import neighbour_vote_agreement                      # noqa: E402
from src.models import REGISTRY, build_model                          # noqa: E402
from src.retrieval import (VPTree, _head_linear, apply_pca, benchmark,  # noqa: E402
                           brute_force_knn, build_index, embed, find_neighbours,
                           fit_pca, load_checkpoint, neighbour_labels)

K_VALUES = (1, 5, 10, 40)   # 40 is bigger than the default leaf size (16)


class TestVPTree(unittest.TestCase):
    def assert_same_as_brute_force(self, points, queries, k_values=K_VALUES, **tree_args):
        tree = VPTree(points, **tree_args)
        for k in k_values:
            for q in queries:
                tree_idx, tree_dist = tree.query(q, k)
                brute_idx, brute_dist = brute_force_knn(points, q, k)
                np.testing.assert_array_equal(tree_idx, brute_idx)
                np.testing.assert_array_equal(tree_dist, brute_dist)

    def test_tree_equals_brute_force_random_data(self):
        rng = np.random.default_rng(0)
        for dim in (2, 8, 32):
            with self.subTest(dim=dim):
                self.assert_same_as_brute_force(rng.standard_normal((500, dim)),
                                                rng.standard_normal((20, dim)))

    def test_tree_equals_brute_force_with_duplicates_and_ties(self):
        # Only 9 different points on a 3 x 3 grid, so most distances are tied.
        rng = np.random.default_rng(1)
        points = rng.integers(0, 3, (300, 2)).astype(float)
        queries = rng.integers(0, 3, (20, 2)).astype(float)
        self.assert_same_as_brute_force(points, queries)

    def test_equal_distances_break_by_smaller_index(self):
        # Every point is at distance 1 from the query: the smaller index wins.
        points = np.array([[0.0], [2.0], [0.0], [2.0]])
        brute_idx, _ = brute_force_knn(points, [1.0], k=3)
        np.testing.assert_array_equal(brute_idx, [0, 1, 2])
        for leaf_size in (1, 16):
            tree_idx, tree_dist = VPTree(points, leaf_size=leaf_size).query([1.0], k=3)
            np.testing.assert_array_equal(tree_idx, [0, 1, 2])
            np.testing.assert_array_equal(tree_dist, [1.0, 1.0, 1.0])

    def test_k_larger_than_n_returns_everything(self):
        points = np.random.default_rng(2).standard_normal((7, 3))
        tree_idx, tree_dist = VPTree(points, leaf_size=2).query(np.zeros(3), k=20)
        brute_idx, brute_dist = brute_force_knn(points, np.zeros(3), k=20)
        self.assertEqual(len(tree_idx), 7)
        np.testing.assert_array_equal(tree_idx, brute_idx)
        np.testing.assert_array_equal(tree_dist, brute_dist)

    def test_query_in_database_is_found_first(self):
        points = np.random.default_rng(3).standard_normal((200, 5))
        tree = VPTree(points, leaf_size=4)
        for i in (0, 57, 199):
            idx, dist = tree.query(points[i], k=3)
            self.assertEqual(idx[0], i)
            self.assertEqual(dist[0], 0.0)

    def test_leaf_size_extremes_still_exact(self):
        rng = np.random.default_rng(4)
        points = rng.standard_normal((120, 4))
        queries = rng.standard_normal((10, 4))
        for leaf_size in (1, 120, 500):
            with self.subTest(leaf_size=leaf_size):
                self.assert_same_as_brute_force(points, queries, leaf_size=leaf_size)

    def test_tree_prunes_in_low_dimension(self):
        # In 2-D the triangle inequality skips most of the tree.
        rng = np.random.default_rng(5)
        n = 2000
        tree = VPTree(rng.random((n, 2)))
        queries = rng.random((50, 2))
        for q in queries:
            tree.query(q, k=1)
        self.assertLess(tree.n_distance_computations / len(queries), 0.5 * n)

    def test_bad_inputs_raise(self):
        points = np.zeros((5, 2))
        with self.assertRaises(ValueError):
            VPTree(points).query(np.zeros(2), k=0)
        with self.assertRaises(ValueError):
            brute_force_knn(points, np.zeros(2), k=0)
        with self.assertRaises(ValueError):
            VPTree(np.zeros((0, 2)))
        with self.assertRaises(ValueError):
            brute_force_knn(np.zeros((0, 2)), np.zeros(2), k=1)


class TestPCA(unittest.TestCase):
    def test_pca_shapes_dtype_and_orthonormal_components(self):
        x = np.random.default_rng(0).standard_normal((100, 12))
        pca = fit_pca(x, n_components=5)
        self.assertEqual(pca["mean"].shape, (12,))
        self.assertEqual(pca["components"].shape, (5, 12))
        self.assertEqual(pca["explained_variance_ratio"].shape, (5,))
        self.assertEqual(pca["mean"].dtype, np.float32)
        self.assertEqual(pca["components"].dtype, np.float32)
        self.assertEqual(pca["explained_variance_ratio"].dtype, np.float64)
        np.testing.assert_allclose(pca["components"] @ pca["components"].T, np.eye(5), atol=1e-5)
        projected = apply_pca(pca, x)
        self.assertEqual(projected.shape, (100, 5))
        self.assertEqual(projected.dtype, np.float32)

    def test_pca_uses_train_mean_for_queries(self):
        train = np.random.default_rng(1).standard_normal((80, 6)) + 10.0
        pca = fit_pca(train, n_components=3)
        np.testing.assert_allclose(apply_pca(pca, train).mean(axis=0), 0.0, atol=1e-4)
        np.testing.assert_array_equal(apply_pca(pca, pca["mean"][None, :]), np.zeros((1, 3)))

    def test_pca_full_rank_keeps_distances(self):
        # With as many components as dimensions PCA is only a rotation.
        x = np.random.default_rng(2).standard_normal((40, 6))
        projected = apply_pca(fit_pca(x, n_components=6), x)
        before = np.linalg.norm(x[:, None] - x[None, :], axis=2)
        after = np.linalg.norm(projected[:, None] - projected[None, :], axis=2)
        np.testing.assert_allclose(after, before, atol=1e-4)

    def test_pca_too_many_components_raises(self):
        x = np.zeros((10, 4))
        for bad in (0, 5):
            with self.assertRaises(ValueError):
                fit_pca(x, n_components=bad)


class TestEmbed(unittest.TestCase):
    EXPECTED = {"cnn_small": 128, "cnn_deep": 512, "cnn_residual": 256,
                "resnet18": 512, "mobilenet_v2": 1280, "efficientnet_b0": 1280}

    def test_embedding_shape_on_every_registry_model(self):
        self.assertEqual(set(REGISTRY), set(self.EXPECTED))
        x = torch.randn(2, 1, 28, 28)
        for name, expected in self.EXPECTED.items():
            with self.subTest(model=name):
                emb, labels = embed(build_model(name, 1, 4), x)
                self.assertEqual(emb.shape, (2, expected))
                self.assertEqual(emb.dtype, np.float32)
                self.assertIsNone(labels)

    def test_embedding_feeds_the_head(self):
        # head(embedding) must give the model's own logits.
        torch.manual_seed(0)
        model = build_model("cnn_residual", 1, 3).eval()
        x = torch.randn(4, 1, 28, 28)
        emb, _ = embed(model, x)
        with torch.no_grad():
            logits = model(x)
            from_head = _head_linear(model)(torch.from_numpy(emb))
        torch.testing.assert_close(from_head, logits, atol=1e-5, rtol=1e-5)

    def test_embed_runs_in_eval_mode_and_restores_state(self):
        torch.manual_seed(1)
        model = build_model("cnn_small", 1, 4, dropout=0.5)
        model.train()
        x = torch.randn(6, 1, 28, 28)
        first, _ = embed(model, x)
        second, _ = embed(model, x)
        np.testing.assert_array_equal(first, second)   # no dropout, no batch statistics
        self.assertTrue(model.training)
        self.assertEqual(len(_head_linear(model)._forward_pre_hooks), 0)

    def test_embed_from_loader_matches_tensor(self):
        torch.manual_seed(2)
        model = build_model("cnn_small", 1, 4)
        x = torch.randn(10, 1, 28, 28)
        y = torch.arange(10).reshape(10, 1) % 4        # MedMNIST labels come as (N, 1)
        loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
        from_loader, labels = embed(model, loader)
        from_tensor, _ = embed(model, x, batch_size=4)
        self.assertEqual(labels.shape, (10,))
        self.assertEqual(labels.dtype, np.int64)
        np.testing.assert_array_equal(labels, y.reshape(-1).numpy())
        np.testing.assert_allclose(from_loader, from_tensor, atol=1e-6)


class TestCheckpoint(unittest.TestCase):
    def _checkpoint(self, model):
        # The 13 keys train.py writes to models/<stem>.pth.
        return {"state_dict": model.state_dict(), "model_name": "cnn_small",
                "dataset": "octmnist", "seed": 0, "fraction": 1.0, "size": 28,
                "model_kwargs": {"depth": 2}, "variant": None, "best_epoch": 3,
                "in_channels": 1, "n_classes": 3, "mean": [0.19], "std": [0.2]}

    def test_checkpoint_round_trip(self):
        torch.manual_seed(3)
        model = build_model("cnn_small", 1, 3, depth=2).eval()
        x = torch.randn(2, 1, 28, 28)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cnn_small_octmnist_seed0_frac1_size28.pth"
            torch.save(self._checkpoint(model), path)
            loaded, info = load_checkpoint(path)
        with torch.no_grad():
            torch.testing.assert_close(loaded(x), model(x))
        self.assertFalse(loaded.training)
        self.assertEqual(info["mean"], [0.19])
        self.assertNotIn("state_dict", info)

    def test_checkpoint_missing_key_raises(self):
        ckpt = self._checkpoint(build_model("cnn_small", 1, 3, depth=2))
        del ckpt["n_classes"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.pth"
            torch.save(ckpt, path)
            with self.assertRaises(ValueError):
                load_checkpoint(path)


class TestHandOff(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(6)
        self.train = rng.standard_normal((200, 16)).astype(np.float32)
        self.labels = rng.integers(0, 4, 200)
        self.queries = rng.standard_normal((7, 16)).astype(np.float32)
        self.index = build_index(self.train, self.labels, n_components=8)

    def test_find_neighbours_shapes_and_abstain_handoff(self):
        res = find_neighbours(self.index, self.queries, k=5)
        for key, dtype in (("indices", np.int64), ("labels", np.int64), ("distances", np.float64)):
            self.assertEqual(res[key].shape, (7, 5))
            self.assertEqual(res[key].dtype, dtype)
        np.testing.assert_array_equal(res["labels"], self.labels[res["indices"]])
        self.assertTrue(np.all(np.diff(res["distances"], axis=1) >= 0))   # nearest first
        one = find_neighbours(self.index, self.queries[0], k=5)
        self.assertEqual(one["indices"].shape, (1, 5))
        votes = neighbour_labels(self.index, self.queries, k=5)
        np.testing.assert_array_equal(votes, res["labels"])
        predicted = np.arange(7) % 4
        agreement = neighbour_vote_agreement(predicted, votes)
        self.assertEqual(agreement.shape, (7,))
        self.assertTrue(np.all((agreement >= 0) & (agreement <= 1)))

    def test_find_neighbours_matches_brute_force_in_pca_space(self):
        res = find_neighbours(self.index, self.queries, k=5)
        projected = apply_pca(self.index["pca"], self.queries)
        for row, q in enumerate(projected):
            idx, dist = brute_force_knn(self.index["tree"].points, q, k=5)
            np.testing.assert_array_equal(res["indices"][row], idx)
            np.testing.assert_array_equal(res["distances"][row], dist)

    def test_benchmark_returns_expected_keys(self):
        rows = benchmark(sizes=(100, 200), dim=8, n_queries=5)
        self.assertEqual(len(rows), 2)
        keys = {"n", "dim", "k", "n_queries", "build_seconds", "tree_seconds", "brute_seconds",
                "tree_distances", "brute_distances", "same_neighbours"}
        for row, n in zip(rows, (100, 200)):
            self.assertEqual(set(row), keys)
            self.assertEqual(row["n"], n)
            self.assertEqual(row["brute_distances"], n)
            self.assertTrue(row["same_neighbours"])


if __name__ == "__main__":
    unittest.main()
