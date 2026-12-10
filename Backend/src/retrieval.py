"""Retrieval index (Part D, Baton 7.1-7.2): find the training cases closest to a new image.

Run the self-check from the Backend/ folder:  python -m src.retrieval

Pipeline (plan, Baton 7):
1. embed(model, data) returns the vector that goes INTO the model's last Linear
   layer (the penultimate layer), one row per image. A forward pre-hook on that
   Linear catches it, so models.py stays unchanged and every registry model works.
2. fit_pca(train_embeddings, n_components) is fitted on the TRAIN split only;
   apply_pca() projects the train set and every query with the same mean and
   the same components.
3. VPTree(points) does exact k-nearest-neighbour search with Euclidean distance.
   It returns exactly the same neighbours as brute_force_knn(): both order the
   candidates by (distance, index), so equal distances go to the smaller index.
4. benchmark() counts distance computations and wall-clock time, tree against
   brute force, as the database grows (Baton 7.2).

Hand-off contract (abstain.py and the website):
    index = build_index(train_embeddings, train_labels, n_components=32)
    result = find_neighbours(index, query_embeddings, k=5)
        query_embeddings: (m, d) raw embeddings from embed(), or one (d,) vector
        result["indices"]:   (m, k) int64, row numbers in the training split
        result["labels"]:    (m, k) int64, true labels of those training cases
        result["distances"]: (m, k) float64, Euclidean distance in PCA space
        Each row is sorted nearest first. If k is larger than the database,
        k becomes the database size.
    neighbour_labels(index, query_embeddings, k=5) gives result["labels"], the
        (m, k) array that abstain.neighbour_vote_agreement(predicted,
        neighbour_labels) expects, with predicted = probs.argmax(axis=1).
    Website: row 0 of find_neighbours(index, embed(model, image_batch)[0], k=5)
        gives the five (index, label, distance) triples to show.

Indices are positions in the data given to embed(). Use an UNSHUFFLED loader
(shuffle=False) so that index i is training image i. A query that is itself in
the database finds itself first, at distance 0.
load_checkpoint(path) rebuilds a model saved as models/<stem>.pth with
build_model() and the metadata stored in the file. It does not import train.py.
"""
import heapq
import time

import numpy as np
import torch
import torch.nn as nn

from src.models import build_model

_SLACK = 1e-9  # keeps pruning safe against float rounding in the triangle inequality


# ---- Embeddings from the penultimate layer -----------------------------------

def _head_linear(model):
    """The model's last nn.Linear layer: the one that turns embeddings into logits."""
    # ponytail: last nn.Linear is the head for all 6 registry models; look the head up by name
    # if a model ever ends in something else.
    linears = [module for module in model.modules() if isinstance(module, nn.Linear)]
    if not linears:
        raise ValueError("model has no nn.Linear layer, so there is no head to read from")
    return linears[-1]


def embed(model, data, device="cpu", batch_size=256):
    """Penultimate-layer embeddings: the input of the head, one row per image.

    data: a tensor (n, c, h, w), cut into chunks of batch_size, or an iterable
        of (x, y) batches such as a DataLoader. The model must already be on
        `device`.
    Returns (embeddings, labels): embeddings is float32 (n, d) with
        d = head.in_features; labels is int64 (n,) for a loader, None for a tensor.
    """
    head = _head_linear(model)
    store, labels = [], []
    was_training = model.training
    model.eval()  # eval mode: dropout off and BatchNorm uses its saved statistics
    # The pre-hook runs just BEFORE the head, so inputs[0] is the embedding.
    handle = head.register_forward_pre_hook(
        lambda module, inputs: store.append(inputs[0].detach().cpu()))
    try:
        with torch.no_grad():
            if torch.is_tensor(data):
                for start in range(0, len(data), batch_size):
                    model(data[start:start + batch_size].to(device))
            else:
                for x, y in data:
                    model(x.to(device))
                    labels.append(torch.as_tensor(y).reshape(-1))  # (N, 1) -> (N,)
    finally:
        # Always clean up, even after an error: no hook left behind, mode restored.
        handle.remove()
        model.train(was_training)
    embeddings = torch.cat(store).numpy().astype(np.float32)
    if torch.is_tensor(data):
        return embeddings, None
    return embeddings, torch.cat(labels).numpy().astype(np.int64)


def load_checkpoint(path, device="cpu"):
    """Rebuild a saved model from models/<stem>.pth. Returns (model, info).

    info holds every key of the file except state_dict (mean, std, dataset, seed, ...).
    """
    # weights_only=True: only tensors and plain Python values are loaded, no other code.
    ckpt = torch.load(path, map_location=device, weights_only=True)
    for key in ("state_dict", "model_name", "in_channels", "n_classes"):
        if key not in ckpt:
            raise ValueError(f"checkpoint {path} has no {key!r} key")
    model = build_model(ckpt["model_name"], ckpt["in_channels"], ckpt["n_classes"],
                        **(ckpt.get("model_kwargs") or {}))
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device).eval()
    info = {key: value for key, value in ckpt.items() if key != "state_dict"}
    return model, info


# ---- PCA (fitted on the train split only) ------------------------------------

def fit_pca(x, n_components=32):
    """PCA of the rows of x. Returns {"mean", "components", "explained_variance_ratio"}."""
    x = np.asarray(x, dtype=np.float32)
    n, d = x.shape
    if not 1 <= n_components <= min(n, d):
        raise ValueError(f"n_components must be between 1 and {min(n, d)}, got {n_components}")
    mean = x.mean(axis=0)
    # ponytail: full SVD of the train matrix (~0.5 GB at 97k x 1280 float32); use eigh of the
    # d x d covariance if memory runs out.
    _, s, vt = np.linalg.svd(x - mean, full_matrices=False)
    components = vt[:n_components]
    # An SVD may return a component or its negative. Flip each one so its largest
    # entry (by size) is positive: the same data then always gives the same answer.
    biggest = components[np.arange(n_components), np.abs(components).argmax(axis=1)]
    components = components * np.where(biggest < 0, -1.0, 1.0)[:, None]
    variance = s.astype(np.float64) ** 2
    return {"mean": mean.astype(np.float32),
            "components": components.astype(np.float32),
            "explained_variance_ratio": variance[:n_components] / variance.sum()}


def apply_pca(pca, x):
    """Project rows of x with the TRAIN mean and components: float32 (n, n_components)."""
    x = np.asarray(x, dtype=np.float32)
    return ((x - pca["mean"]) @ pca["components"].T).astype(np.float32)


# ---- Exact k-nearest neighbours ------------------------------------------------

def _distances(points, q):
    """Euclidean distance from q to every row of points (float64).

    This is the ONLY distance function: brute force, the tree's vantage points
    and the tree's leaves all call it, so equal points give bit-identical distances.
    """
    return np.sqrt(((points - q) ** 2).sum(axis=1))


def brute_force_knn(points, query, k=5):
    """The k nearest rows of points, checked one by one. Returns (indices, distances)."""
    points = np.asarray(points, dtype=np.float64)
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    if len(points) == 0:
        raise ValueError("no points to search")
    q = np.asarray(query, dtype=np.float64).reshape(-1)
    d = _distances(points, q)
    # A stable sort keeps equal distances in index order: smaller index first.
    order = np.argsort(d, kind="stable")[:min(k, len(points))]
    return order.astype(np.int64), d[order]


def _offer(heap, k, dist, index):
    # heap keeps the k best (distance, index) keys; stored negated so heap[0] is the WORST one
    item = (-dist, -index)
    if len(heap) < k:
        heapq.heappush(heap, item)
    elif item > heap[0]:          # same as (dist, index) < worst (dist, index)
        heapq.heapreplace(heap, item)


class VPTree:
    """Vantage-point tree (Yianilos 1993) for exact k-nearest-neighbour search.

    Each inner node picks one point (the vantage point) and splits the other
    points at the median distance mu to it: "inside" points are at distance
    <= mu, "outside" points at distance >= mu. A search skips a whole side
    when the triangle inequality proves every point there is too far away.
    n_distance_computations counts the distances computed by query().
    """

    def __init__(self, points, leaf_size=16, seed=0):
        self.points = np.ascontiguousarray(points, dtype=np.float64)
        if self.points.ndim != 2 or len(self.points) == 0:
            raise ValueError("points must be a non-empty (n, d) array")
        if leaf_size < 1:
            raise ValueError("leaf_size must be at least 1")
        self.leaf_size = leaf_size
        self.n_distance_computations = 0
        # ponytail: recursive build/search, depth ~log2(n/leaf_size); fine to millions of points.
        self.root = self._build(np.arange(len(self.points)), np.random.default_rng(seed))

    def _build(self, idx, rng):
        if len(idx) <= self.leaf_size:
            return {"leaf": idx}
        # ponytail: random vantage point; Yianilos' best-spread choice from a sample if pruning
        # is poor.
        pick = rng.integers(len(idx))
        vp = idx[pick]
        rest = np.delete(idx, pick)
        d = _distances(self.points[rest], self.points[vp])
        order = np.argsort(d, kind="stable")
        # Split by POSITION at the median, so the tree stays balanced even when
        # many points are at the same distance (or are all duplicates).
        half = (len(rest) + 1) // 2
        return {"vp": int(vp),
                "mu": float(d[order[half - 1]]),
                "inside": self._build(rest[order[:half]], rng),
                "outside": self._build(rest[order[half:]], rng) if half < len(rest) else None}

    def query(self, query, k=5):
        """The k nearest points to query. Returns (indices int64, distances float64)."""
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        q = np.asarray(query, dtype=np.float64).reshape(-1)
        k = min(k, len(self.points))
        heap = []
        # ponytail: one query at a time in Python; batch or vectorise if abstention over a whole
        # test split is too slow.
        self._search(self.root, q, k, heap)
        best = sorted((-a, -b) for a, b in heap)   # (distance, index), nearest first
        return (np.array([i for _, i in best], dtype=np.int64),
                np.array([dist for dist, _ in best], dtype=np.float64))

    def _search(self, node, q, k, heap):
        if "leaf" in node:
            idx = node["leaf"]
            d = _distances(self.points[idx], q)
            self.n_distance_computations += len(idx)
            for dist, i in zip(d.tolist(), idx.tolist()):
                _offer(heap, k, dist, i)
            return
        v, mu = node["vp"], node["mu"]
        dv = float(_distances(self.points[v:v + 1], q)[0])
        self.n_distance_computations += 1
        _offer(heap, k, dv, v)
        # Visit the side the query falls in first: it most likely holds the neighbours.
        sides = ("inside", "outside") if dv <= mu else ("outside", "inside")
        for side in sides:
            child = node[side]
            if child is None:
                continue
            tau = -heap[0][0] if len(heap) == k else float("inf")   # k-th best distance so far
            bound = dv - mu if side == "inside" else mu - dv   # lower bound on d(q, p) in that child
            if bound <= tau + _SLACK * (1.0 + tau):            # skip ONLY if strictly worse than tau
                self._search(child, q, k, heap)


# ---- Hand-off to abstain.py and the website ------------------------------------

def build_index(embeddings, labels, n_components=32, leaf_size=16, seed=0):
    """PCA on the train embeddings, then a VP-tree on the projected points."""
    labels = np.asarray(labels).reshape(-1).astype(np.int64)
    if len(labels) != len(embeddings):
        raise ValueError("one label per embedding, please")
    pca = fit_pca(embeddings, n_components)
    return {"pca": pca,
            "tree": VPTree(apply_pca(pca, embeddings), leaf_size=leaf_size, seed=seed),
            "labels": labels}


def find_neighbours(index, query_embeddings, k=5):
    """k nearest training cases for every query. See the module docstring for the shapes."""
    queries = np.asarray(query_embeddings, dtype=np.float32)
    if queries.ndim == 1:
        queries = queries[None, :]   # one (d,) vector -> (1, d)
    answers = [index["tree"].query(row, k) for row in apply_pca(index["pca"], queries)]
    indices = np.stack([found for found, _ in answers])
    distances = np.stack([dist for _, dist in answers])
    return {"indices": indices, "labels": index["labels"][indices], "distances": distances}


def neighbour_labels(index, query_embeddings, k=5):
    """(m, k) labels of the neighbours: the input of abstain.neighbour_vote_agreement()."""
    return find_neighbours(index, query_embeddings, k)["labels"]


# ---- Benchmark (Baton 7.2) -------------------------------------------------------

def benchmark(data=None, sizes=(1000, 2000, 5000, 10000, 20000, 50000), n_queries=50, k=5,
              dim=32, leaf_size=16, seed=0):
    """Tree against brute force as the database grows. Returns one dict per size.

    Times are seconds per query (build_seconds is the whole build). tree_distances
    is the mean number of distances the tree computed per query; brute force always
    computes n of them.
    """
    if data is None:
        # ponytail: Gaussian data is the hard case for trees; pass real PCA'd embeddings as data=
        # for the report numbers.
        data = np.random.default_rng(seed).standard_normal((max(sizes) + n_queries, dim))
    data = np.asarray(data, dtype=np.float64)
    order = np.random.default_rng(seed).permutation(len(data))
    queries, pool = data[order[:n_queries]], data[order[n_queries:]]
    rows = []
    for n in sizes:
        if n > len(pool):
            raise ValueError(f"size {n} is larger than the {len(pool)} rows left after the queries")
        points = pool[:n]
        start = time.perf_counter()
        tree = VPTree(points, leaf_size=leaf_size, seed=seed)
        build_seconds = time.perf_counter() - start
        tree.n_distance_computations = 0

        start = time.perf_counter()
        tree_answers = [tree.query(q, k) for q in queries]
        tree_seconds = (time.perf_counter() - start) / n_queries

        start = time.perf_counter()
        brute_answers = [brute_force_knn(points, q, k) for q in queries]
        brute_seconds = (time.perf_counter() - start) / n_queries

        same = all(np.array_equal(ti, bi) and np.array_equal(td, bd)
                   for (ti, td), (bi, bd) in zip(tree_answers, brute_answers))
        rows.append({"n": n, "dim": data.shape[1], "k": k, "n_queries": n_queries,
                     "build_seconds": build_seconds, "tree_seconds": tree_seconds,
                     "brute_seconds": brute_seconds,
                     "tree_distances": tree.n_distance_computations / n_queries,
                     "brute_distances": n, "same_neighbours": same})
    return rows


# ---- Self-check ------------------------------------------------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(0)

    # 1. The tree gives exactly the brute-force answer, on random data and on
    #    data full of duplicates (many equal distances, so the tie rule matters).
    cases = {
        "random": (rng.standard_normal((400, 8)), rng.standard_normal((20, 8))),
        "duplicate": (rng.integers(0, 3, (300, 2)).astype(float),
                      rng.integers(0, 3, (20, 2)).astype(float)),
    }
    for name, (points, queries) in cases.items():
        tree = VPTree(points)
        for k in (1, 5, 40):
            for q in queries:
                tree_idx, tree_dist = tree.query(q, k)
                brute_idx, brute_dist = brute_force_knn(points, q, k)
                assert np.array_equal(tree_idx, brute_idx), (name, k)
                assert np.array_equal(tree_dist, brute_dist), (name, k)
        print(f"VP-tree == brute force on {name} data (k = 1, 5, 40)")

    # 2. cnn_small gives one 128-number embedding per image.
    emb, emb_labels = embed(build_model("cnn_small", 1, 4), torch.randn(3, 1, 28, 28))
    assert emb.shape == (3, 128) and emb.dtype == np.float32 and emb_labels is None
    print("embed(cnn_small) shape:", emb.shape)

    # 3. A small benchmark on synthetic Gaussian data (demo numbers, not results).
    for row in benchmark(sizes=(500, 1000)):
        assert row["same_neighbours"]
        print(f"n={row['n']}: tree {row['tree_distances']:.0f} distances and "
              f"{row['tree_seconds'] * 1000:.2f} ms per query, brute {row['brute_distances']} "
              f"distances and {row['brute_seconds'] * 1000:.2f} ms per query")

    print("retrieval self-check OK")
