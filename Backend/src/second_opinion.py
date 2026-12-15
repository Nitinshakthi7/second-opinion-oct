"""Second Opinion measurements on the saved runs: abstention, simulated triage, retrieval.

Notes (what these numbers do NOT prove): the neighbours come from the model's own backbone, so
they are not an independent second opinion; softmax confidence is not calibrated; the triage
queue is synthetic and only the margins are real; the results hold for the official MedMNIST
splits and 3 seeds; retrieval shows similarity, not the model's reasoning; abstention is not a
safety guarantee.

Run from the Backend/ folder. CPU only, no training, nothing is downloaded:
    python -m src.second_opinion abstention --data <Backend folder of the runs>
    python -m src.second_opinion triage     --data <Backend folder of the runs>
    python -m src.second_opinion retrieval  --data <Backend folder of the runs>

--data is only read (models/<stem>_probs.npz and models/<stem>.pth). Results go to results/,
figures to results/figures/, and embeddings to models/so_cache/ (git-ignored; delete the
folder to recompute them). Every confidence threshold is picked on the VALIDATION split only.
The achieved test coverage is reported next to the target coverage.
"""
import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.abstain import (abstain_report, combined_confidence, confidence_margin,
                         confidence_scores, neighbour_vote_agreement,
                         plot_risk_coverage, risk_coverage_curve)
from src.retrieval import (apply_pca, benchmark, brute_force_knn, build_index, embed,
                           find_neighbours, load_checkpoint)
from src.triage import (Case, simulate, triage_metrics, urgency_from_confidence,
                        plot_priority_vs_fifo)

BACKEND = Path(__file__).resolve().parents[1]
STEM_RE = re.compile(r"^(?P<model>.+)_(?P<dataset>[a-z]+mnist)_seed(?P<seed>\d+)"
                     r"_frac1_size28(?P<cw>_class_weighted)?$")
TARGETS = (0.80, 0.85, 0.90)
SCORES = ("margin", "entropy")
NEIGHBOUR_WEIGHT = 0.5          # fixed up front, never tuned
K = 5                           # neighbours per query
PCA_DIM = 32
ORDERS = ("fifo", "priority_ageing", "priority_no_ageing")
ABSTENTION_COLUMNS = ["model", "dataset", "seed", "loss", "score", "n_val", "n_test",
                      "overall_acc", "target_coverage", "threshold", "threshold_source",
                      "achieved_coverage", "n_answered", "selective_acc", "acc_on_deferred",
                      "aurc"]
FOOTNOTE = ("Threshold picked on validation; official MedMNIST split, 3 seeds. "
            "Not a safety guarantee.")


# ---- Shared helpers ------------------------------------------------------------------

def write_csv(df, path):
    """CSV with LF line endings (pandas writes CRLF on Windows by default)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")
    return path


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _save(fig, path, footnote=FOOTNOTE):
    plt = _plt()
    fig.subplots_adjust(bottom=0.2)
    fig.text(0.5, 0.01, footnote, ha="center", va="bottom", fontsize=7, color="#555")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def list_runs(data):
    """Every models/*_probs.npz of the runs folder (top level only), parsed from its name."""
    runs = []
    for path in sorted((Path(data) / "models").glob("*_probs.npz")):
        match = STEM_RE.match(path.name[:-len("_probs.npz")])
        if match is None:
            raise ValueError(f"unexpected file name {path.name}")
        runs.append({"stem": path.name[:-len("_probs.npz")], "path": path,
                     "model": match["model"], "dataset": match["dataset"],
                     "seed": int(match["seed"]),
                     "loss": "class_weighted" if match["cw"] else "plain"})
    return runs


def load_probs(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def score_rows(meta, probs, score_name, scores_val, scores_test, targets=TARGETS):
    """One row per target coverage. ALWAYS uses the validation split to pick the threshold."""
    y_val, y_test = probs["val_labels"], probs["test_labels"]
    pred_val, pred_test = probs["val_probs"].argmax(axis=1), probs["test_probs"].argmax(axis=1)
    report = abstain_report(y_test, pred_test, scores_test, y_val, pred_val, scores_val,
                            coverages=targets)
    assert report["threshold_source"] == "validation", "threshold must come from validation"
    aurc = float(np.mean(report["curve"]["risk"]))
    rows = []
    for target in targets:
        point = report["operating_points"][f"{target:.2f}"]
        rows.append({"model": meta["model"], "dataset": meta["dataset"], "seed": meta["seed"],
                     "loss": meta["loss"], "score": score_name, "n_val": len(y_val),
                     "n_test": report["n_test"], "overall_acc": report["overall_accuracy"],
                     "target_coverage": target, "threshold": point["threshold"],
                     "threshold_source": report["threshold_source"],
                     "achieved_coverage": point["coverage"], "n_answered": point["n_answered"],
                     "selective_acc": point["selective_accuracy"],
                     "acc_on_deferred": point["accuracy_on_deferred"], "aurc": aurc})
    return rows, report


# ---- Abstention on every saved run -----------------------------------------------------

def abstention_rows(runs):
    """Margin and entropy scores at every target for every run. Returns a DataFrame."""
    rows = []
    for meta in runs:
        probs = load_probs(meta["path"])
        for name in SCORES:
            s_val = confidence_scores(probs["val_probs"], name)
            s_test = confidence_scores(probs["test_probs"], name)
            rows += score_rows(meta, probs, name, s_val, s_test)[0]
    return pd.DataFrame(rows, columns=ABSTENTION_COLUMNS)


def summarise_abstention(df):
    """Mean and sd over seeds. Hard datasets (low overall accuracy) come first."""
    df = df.assign(gain=df["selective_acc"] - df["overall_acc"])
    keys = ["model", "dataset", "loss", "score", "target_coverage"]
    g = df.groupby(keys, sort=False)
    out = g.agg(n_seeds=("seed", "nunique"),
                overall_acc_mean=("overall_acc", "mean"), overall_acc_sd=("overall_acc", "std"),
                achieved_coverage_mean=("achieved_coverage", "mean"),
                achieved_coverage_sd=("achieved_coverage", "std"),
                selective_acc_mean=("selective_acc", "mean"),
                selective_acc_sd=("selective_acc", "std"),
                gain_mean=("gain", "mean")).reset_index()
    return out.sort_values(["overall_acc_mean"] + keys, kind="stable").reset_index(drop=True)


def plot_abstention(meta, out_dir):
    probs = load_probs(meta["path"])
    scores = confidence_scores(probs["val_probs"], "margin")
    rows, report = score_rows(meta, probs, "margin", scores,
                              confidence_scores(probs["test_probs"], "margin"))
    fig = plot_risk_coverage(report)
    fig.axes[0].set_title(f"{meta['dataset']}, cnn_residual seed 0, threshold from validation",
                          fontsize=10)
    _save(fig, Path(out_dir) / "figures" / f"risk_coverage_cnn_residual_{meta['dataset']}.png")


def run_abstention(data, out_dir):
    runs = list_runs(data)
    df = abstention_rows(runs)
    assert (df["threshold_source"] == "validation").all()
    write_csv(df, Path(out_dir) / "abstention.csv")
    summary = summarise_abstention(df)
    write_csv(summary, Path(out_dir) / "abstention_summary.csv")
    for meta in runs:
        if meta["model"] == "cnn_residual" and meta["loss"] == "plain" and meta["seed"] == 0:
            plot_abstention(meta, out_dir)
    print(f"abstention: {len(runs)} runs, {len(df)} rows, {len(summary)} summary rows")
    return df, summary


# ---- Simulated triage on real margins --------------------------------------------------

def triage_one(cases, wrong, max_wait):
    """Metrics of the three reading orders for one worklist. wrong[int(case_id)] = model error."""
    served_by = {"fifo": simulate(cases, mode="fifo"),
                 "priority_ageing": simulate(cases, mode="priority", ageing=True,
                                             max_wait=max_wait),
                 "priority_no_ageing": simulate(cases, mode="priority", ageing=False,
                                                max_wait=max_wait)}
    out = {}
    for order, served in served_by.items():
        m = triage_metrics(served)
        errors = [s.position for s in served if wrong[int(s.case.case_id)]]
        m["mean_position_of_errors"] = float(np.mean(errors)) if errors else float("nan")
        # cases the ageing rule promoted: priority with ageing only (empty for the others)
        m["n_aged"] = (sum(s.wait >= max_wait for s in served) if order == "priority_ageing"
                       else float("nan"))
        out[order] = m
    return out


def _nanmean(x):
    x = np.asarray(x, dtype=float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")


def _nansd(x):
    x = np.asarray(x, dtype=float)
    return float(np.nanstd(x, ddof=1)) if np.isfinite(x).sum() > 1 else float("nan")


def triage_rows(meta, probs, modes=("burst", "worklist"), max_waits=(3, 5, 15),
                n_arrivals=60, n_draws=200):
    """Seeded draws of real test cases into a SIMULATED queue. One row per mode/wait/order."""
    margins = confidence_margin(probs["test_probs"])
    urgency = np.array([urgency_from_confidence(m) for m in margins])
    wrong = probs["test_probs"].argmax(axis=1) != probs["test_labels"]
    rows = []
    for mode in modes:
        arrival = (np.floor(np.arange(n_arrivals) / 2.0) if mode == "burst"
                   else np.zeros(n_arrivals))
        for max_wait in max_waits:
            per_order = {o: [] for o in ORDERS}
            for draw in range(n_draws):
                idx = np.random.default_rng([meta["seed"], draw]).choice(
                    len(urgency), size=n_arrivals, replace=False)
                cases = [Case(str(i), urgency[i], arrival=float(a)) for i, a in zip(idx, arrival)]
                for order, m in triage_one(cases, wrong, max_wait).items():
                    per_order[order].append(m)
            for order in ORDERS:
                ms = per_order[order]
                col = lambda key: [m[key] for m in ms]      # noqa: E731
                rows.append({
                    "model": meta["model"], "dataset": meta["dataset"], "seed": meta["seed"],
                    "arrival_mode": mode, "n_arrivals": n_arrivals, "n_draws": n_draws,
                    "max_wait": max_wait, "order": order,
                    "n_urgent_mean": _nanmean(col("n_urgent")),
                    "mean_position_of_urgent_mean": _nanmean(col("mean_position_of_urgent")),
                    "mean_position_of_urgent_sd": _nansd(col("mean_position_of_urgent")),
                    "max_wait_obs_mean": _nanmean(col("max_wait")),
                    "max_wait_obs_sd": _nansd(col("max_wait")),
                    "max_wait_urgent_mean": _nanmean(col("max_wait_urgent")),
                    "mean_wait_low_mean": _nanmean(col("mean_wait_low")),
                    "mean_position_of_errors_mean": _nanmean(col("mean_position_of_errors")),
                    "n_aged_mean": _nanmean(col("n_aged")),
                    "draws_without_urgent": int(sum(m["n_urgent"] == 0 for m in ms))})
    return rows


def plot_triage(rows, path):
    """Mean urgent position and max wait for seed 0, burst arrivals, max_wait 3."""
    pick = {r["order"]: {"mean_position_of_urgent": r["mean_position_of_urgent_mean"],
                         "max_wait": r["max_wait_obs_mean"]}
            for r in rows if r["seed"] == 0 and r["arrival_mode"] == "burst" and r["max_wait"] == 3}
    fig = plot_priority_vs_fifo({o: pick[o] for o in ORDERS})
    fig.suptitle("SIMULATED queue; urgency from real model margins "
                 "(OCTMNIST, cnn_residual seed 0, burst, max_wait 3)", fontsize=9)
    fig.subplots_adjust(top=0.78)
    _save(fig, path, footnote="Synthetic queue: only the margins are real. Mean over 200 seeded "
                              "draws of 60 test cases.")


def run_triage(data, out_dir, seeds=(0, 1, 2), n_draws=200):
    rows = []
    for meta in list_runs(data):
        if (meta["model"], meta["dataset"], meta["loss"]) == ("cnn_residual", "octmnist", "plain") \
                and meta["seed"] in seeds:
            rows += triage_rows(meta, load_probs(meta["path"]), n_draws=n_draws)
    df = pd.DataFrame(rows)
    write_csv(df, Path(out_dir) / "triage_simulated.csv")
    plot_triage(rows, Path(out_dir) / "figures" / "triage_octmnist_simulated.png")
    print(f"triage: {len(df)} rows")
    return df


# ---- Retrieval on OCTMNIST --------------------------------------------------------------

def to_tensor(imgs, info):
    """uint8 images (n, 28, 28) -> normalised float tensor (n, 1, 28, 28), as in src/datasets.py."""
    x = torch.from_numpy(np.asarray(imgs, dtype=np.float32) / 255.0)[:, None]
    mean = torch.tensor(info["mean"]).view(1, -1, 1, 1)
    std = torch.tensor(info["std"]).view(1, -1, 1, 1)
    return (x - mean) / std


def identity_check(index, query_emb, k=K):
    """Tree against brute force on the same PCA points, for every query. Counts exact matches."""
    queries = apply_pca(index["pca"], query_emb)
    tree = index["tree"]
    tree.n_distance_computations = 0
    start = time.perf_counter()
    found = find_neighbours(index, query_emb, k)
    tree_s = time.perf_counter() - start
    start = time.perf_counter()
    brute = [brute_force_knn(tree.points, q, k) for q in queries]
    brute_s = time.perf_counter() - start
    n_identical = sum(bool(np.array_equal(found["indices"][i], bi)
                           and np.array_equal(found["distances"][i], bd))
                      for i, (bi, bd) in enumerate(brute))
    n = len(queries)
    return {"n_queries": n, "n_identical": int(n_identical),
            "tree_ms_per_query": tree_s / n * 1000, "brute_ms_per_query": brute_s / n * 1000,
            "tree_distances_mean": tree.n_distance_computations / n,
            "brute_indices": np.stack([b[0] for b in brute]), "tree_labels": found["labels"]}


def _train_embeddings(stem, model, info, images, cache_dir):
    path = Path(cache_dir) / f"{stem}_train_emb.npy"
    if path.exists():
        return np.load(path)
    emb, _ = embed(model, to_tensor(images, info), device="cpu", batch_size=4096)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, emb)
    return emb


def neighbour_rows(meta, probs, nb_val, nb_test, weight=NEIGHBOUR_WEIGHT):
    """Margin, neighbour agreement and their fixed-weight mix. Returns (rows, reports, cases)."""
    pred_val, pred_test = probs["val_probs"].argmax(axis=1), probs["test_probs"].argmax(axis=1)
    margin_val, margin_test = (confidence_margin(probs["val_probs"]),
                               confidence_margin(probs["test_probs"]))
    agree_val = neighbour_vote_agreement(pred_val, nb_val)
    agree_test = neighbour_vote_agreement(pred_test, nb_test)
    combo_val = combined_confidence(margin_val, agree_val, weight)
    combo_test = combined_confidence(margin_test, agree_test, weight)
    rows, reports = [], {}
    for name, s_val, s_test in (("margin", margin_val, margin_test),
                                ("agreement", agree_val, agree_test),
                                (f"combined_w{weight}", combo_val, combo_test)):
        new, reports[name] = score_rows(meta, probs, name, s_val, s_test)
        rows += new
    cases = pd.DataFrame({"seed": meta["seed"], "test_index": np.arange(len(pred_test)),
                          "true": probs["test_labels"], "pred": pred_test,
                          "margin": margin_test, "agree_of_5": np.rint(agree_test * K).astype(int),
                          "combined": combo_test})
    return rows, reports, cases


def plot_neighbours(meta, true, pred, margin, agree, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, s in (("margin", margin), ("neighbour agreement", agree),
                    (f"combined (weight {NEIGHBOUR_WEIGHT})",
                     combined_confidence(margin, agree, NEIGHBOUR_WEIGHT))):
        cov, risk = risk_coverage_curve(true, pred, s)
        ax.plot(cov, risk, lw=1.8, label=name)
    ax.set_xlabel("Coverage (fraction of cases answered)")
    ax.set_ylabel("Risk (error rate on answered cases)")
    ax.set_title(f"{meta['dataset']}, cnn_residual seed {meta['seed']}: margin vs neighbour "
                 "agreement", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, path, footnote="Neighbours come from the model's own backbone, not an independent opinion.\n"
                              "Agreement has 6 levels, so its curve depends on tie order.")


def plot_benchmark(rows, path):
    plt = _plt()
    n = [r["n"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].plot(n, [r["tree_distances"] for r in rows], "o-", label="VP-tree")
    axes[0].plot(n, [r["brute_distances"] for r in rows], "s-", label="brute force")
    axes[0].set_ylabel("distances computed per query")
    axes[1].plot(n, [r["tree_seconds"] * 1000 for r in rows], "o-", label="VP-tree")
    axes[1].plot(n, [r["brute_seconds"] * 1000 for r in rows], "s-", label="brute force")
    axes[1].set_ylabel("milliseconds per query")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("training cases in the database")
        ax.grid(alpha=0.3, which="both")
        ax.legend()
    fig.suptitle("OCTMNIST, cnn_residual seed 0 embeddings (PCA 32, k=5, Euclidean)", fontsize=10)
    fig.tight_layout()
    _save(fig, path, footnote="Same neighbours from both methods on every size. Pure-Python tree, "
                              "NumPy brute force, CPU.")


def run_retrieval(data, out_dir, medmnist_dir=None, seeds=(0, 1, 2), bench_queries=200,
                  bench_sizes=(1000, 2000, 5000, 10000, 20000, 50000, "full")):
    data, out_dir = Path(data), Path(out_dir)
    cache_dir = BACKEND / "models" / "so_cache"
    medmnist_dir = Path(medmnist_dir) if medmnist_dir else Path.home() / ".medmnist"
    d = np.load(medmnist_dir / "octmnist.npz")
    train_images, val_images, test_images = d["train_images"], d["val_images"], d["test_images"]
    train_labels = d["train_labels"].reshape(-1).astype(np.int64)

    state = {}
    check_rows = []
    for seed in seeds:
        stem = f"cnn_residual_octmnist_seed{seed}_frac1_size28"
        model, info = load_checkpoint(data / "models" / f"{stem}.pth", device="cpu")
        train_emb = _train_embeddings(stem, model, info, train_images, cache_dir)
        x_test = to_tensor(test_images, info)
        test_emb, _ = embed(model, x_test, device="cpu", batch_size=1000)
        probs = load_probs(data / "models" / f"{stem}_probs.npz")
        with torch.no_grad():
            same_pred = float((model(x_test).argmax(1).numpy()
                               == probs["test_probs"].argmax(axis=1)).mean())
        assert same_pred >= 0.99, f"{stem}: recomputed predictions differ from the saved ones"
        index = build_index(train_emb, train_labels, PCA_DIM)
        check = identity_check(index, test_emb, K)
        agree = neighbour_vote_agreement(probs["test_probs"].argmax(axis=1), check["tree_labels"])
        check_rows.append({
            "stem": stem, "seed": seed, "n_train": len(train_emb), "embed_dim": train_emb.shape[1],
            "pca_dim": PCA_DIM,
            "explained_var_32": float(index["pca"]["explained_variance_ratio"].sum()),
            "n_queries": check["n_queries"], "n_identical": check["n_identical"],
            "tree_ms_per_query": check["tree_ms_per_query"],
            "brute_ms_per_query": check["brute_ms_per_query"],
            "tree_distances_mean": check["tree_distances_mean"],
            "label_agreement_mean": float(agree.mean()), "device": "cpu"})
        state[seed] = (model, info, probs, index, check)
        print(f"seed {seed}: identical {check['n_identical']}/{check['n_queries']}, "
              f"tree {check['tree_ms_per_query']:.1f} ms, brute {check['brute_ms_per_query']:.1f} ms, "
              f"saved-prediction match {same_pred:.4f}", flush=True)
    check_df = pd.DataFrame(check_rows)
    write_csv(check_df, out_dir / "retrieval_check.csv")
    if (check_df["n_identical"] != check_df["n_queries"]).any():
        raise RuntimeError("tree and brute force differ: see results/retrieval_check.csv")

    # benchmark on seed 0 (the PCA'd train embeddings, real data)
    first = seeds[0]
    index0 = state[first][3]
    points = index0["tree"].points
    sizes = tuple(len(points) - bench_queries if s == "full" else int(s) for s in bench_sizes)
    bench = benchmark(data=points, sizes=sizes, n_queries=bench_queries, k=K, dim=PCA_DIM)
    stem0 = f"cnn_residual_octmnist_seed{first}_frac1_size28"
    bench_df = pd.DataFrame([{**r, "stem": stem0, "device": "cpu"} for r in bench])
    write_csv(bench_df, out_dir / "retrieval_benchmark.csv")
    plot_benchmark(bench, out_dir / "figures" / "retrieval_benchmark_octmnist.png")
    if not bench_df["same_neighbours"].all():
        raise RuntimeError("tree and brute force differ in the benchmark")

    # neighbour agreement as an abstention score (neighbour labels by exact brute force)
    ab_rows, case_frames = [], []
    for seed in seeds:
        model, info, probs, index, check = state[seed]
        stem = f"cnn_residual_octmnist_seed{seed}_frac1_size28"
        val_emb, _ = embed(model, to_tensor(val_images, info), device="cpu", batch_size=2048)
        val_pts = apply_pca(index["pca"], val_emb)
        nb_val = np.stack([index["labels"][brute_force_knn(index["tree"].points, q, K)[0]]
                           for q in val_pts])
        nb_test = index["labels"][check["brute_indices"]]
        meta = {"model": "cnn_residual", "dataset": "octmnist", "seed": seed, "loss": "plain"}
        rows, reports, cases = neighbour_rows(meta, probs, nb_val, nb_test)
        ab_rows += rows
        case_frames.append(cases)
        if seed == first:
            pred = probs["test_probs"].argmax(axis=1)
            plot_neighbours(meta, probs["test_labels"], pred, confidence_margin(probs["test_probs"]),
                            neighbour_vote_agreement(pred, nb_test),
                            out_dir / "figures" / "risk_coverage_octmnist_neighbours.png")
        print(f"neighbour abstention seed {seed} done", flush=True)
    ab_df = pd.DataFrame(ab_rows, columns=ABSTENTION_COLUMNS)
    assert (ab_df["threshold_source"] == "validation").all()
    write_csv(ab_df, out_dir / "abstention_neighbours_octmnist.csv")
    write_csv(pd.concat(case_frames, ignore_index=True),
              out_dir / "second_opinion_cases_octmnist.csv")
    print(f"retrieval: {len(check_df)} check rows, {len(bench_df)} benchmark rows, "
          f"{len(ab_df)} neighbour-abstention rows")
    return check_df, bench_df, ab_df


# ---- Command line -----------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("abstention", "triage", "retrieval"))
    parser.add_argument("--data", required=True, help="Backend folder of the runs (read only)")
    parser.add_argument("--out", default=str(BACKEND / "results"))
    parser.add_argument("--medmnist", default=None, help="folder holding octmnist.npz")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--bench-queries", type=int, default=200)
    parser.add_argument("--bench-sizes", nargs="+",
                        default=["1000", "2000", "5000", "10000", "20000", "50000", "full"])
    args = parser.parse_args(argv)
    if args.command == "abstention":
        run_abstention(args.data, args.out)
    elif args.command == "triage":
        run_triage(args.data, args.out, seeds=tuple(args.seeds))
    else:
        run_retrieval(args.data, args.out, args.medmnist, tuple(args.seeds),
                      args.bench_queries, tuple(args.bench_sizes))


if __name__ == "__main__":
    main()
