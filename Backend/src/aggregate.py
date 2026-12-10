"""Results statistics (Part D, Baton 7.3): mean +/- std, ranks, Friedman, Nemenyi, CD diagram.

Run the self-check from the Backend/ folder:  python -m src.aggregate

Pipeline (plan, Baton 7 and Appendix C):
1. load_metrics() reads results/metrics.csv and keeps the main grid only
   (fraction 1.0, size 28), one row per (model, dataset, seed).
2. summary_table() gives mean +/- std over the seeds per (model, dataset).
3. rank_table() ranks the models inside each dataset (1 = best, ties get the
   average rank). We compare ranks, never accuracy averaged across datasets.
4. friedman_test() asks: do the models differ at all across the datasets?
5. If yes, the Nemenyi post-hoc test: two models differ when their average
   ranks are at least CD = q_alpha * sqrt(k * (k + 1) / (6 * N)) apart
   (k models, N datasets). cliques() finds the groups joined by a bar in the
   critical difference (CD) diagram, which plot_cd_diagram() draws by hand.
6. run_statistics() does all of it and writes the results table (CSV and
   Markdown), the rank chart and the CD diagram to results/figures/.

alpha=0.05 is the default for both the Friedman test and the CD (owner
decision); alpha=0.10 is also in the table.

With N = 6 datasets the chi-square approximation to the Friedman statistic is crude
(it is meant for many datasets); treat the p-value as a rough guide, report it
honestly, and say so in the report.

The q_alpha values come from Demšar (2006), "Statistical comparisons of
classifiers over multiple data sets", JMLR 7, Table 5, as transcribed from a
secondary source; still to be checked by the owner against the PDF.
scipy is not used: the chi-square p-value is computed by hand (chi2_sf) and
the q_alpha values are a fixed table, so nothing new needs installing.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import METRICS_CSV, RESULTS_DIR

PERFORMANCE_METRICS = ("acc", "auc", "macro_f1", "balanced_acc")   # higher = better
KEY_COLUMNS = ("model", "dataset", "seed", "fraction", "size")       # one run = one key

# Nemenyi critical values q_alpha by number of models k (Demšar 2006, Table 5).
# ponytail: table stops at k = 10 (we have 6 models); add rows from Demšar Table 5 if more
# models join.
Q_ALPHA = {
    0.05: {2: 1.960,
           3: 2.343,    # scipy studentized range / sqrt(2) gives 2.344
           4: 2.569, 5: 2.728, 6: 2.850,
           7: 2.949,    # scipy gives 2.948
           8: 3.031, 9: 3.102, 10: 3.164},
    0.10: {2: 1.645, 3: 2.052, 4: 2.291,
           5: 2.459,    # scipy gives 2.460
           6: 2.589, 7: 2.693, 8: 2.780, 9: 2.855, 10: 2.920},
}


# ---- Reading metrics.csv -------------------------------------------------------

def load_metrics(path=METRICS_CSV, fraction=1.0, size=28):
    """Rows of metrics.csv for one (fraction, size), one row per (model, dataset, seed)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist yet - run the grid first")
    df = pd.read_csv(path)
    missing = [c for c in KEY_COLUMNS + PERFORMANCE_METRICS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing column(s): {missing}")
    # Data-efficiency runs (fraction < 1) and the 64x64 repeat are not the main grid.
    df = df[np.isclose(df["fraction"].astype(float), fraction) & (df["size"] == size)]
    # ponytail: duplicate cells keep the last row in file order; raise instead if merges start
    # producing real conflicts.
    df = df.drop_duplicates(subset=list(KEY_COLUMNS), keep="last")
    if df.empty:
        raise ValueError(f"no rows in {path} with fraction={fraction} and size={size}")
    return df.reset_index(drop=True)


def summary_table(df, metrics=PERFORMANCE_METRICS):
    """One row per (model, dataset): n_seeds, <metric>_mean, <metric>_std.

    std is the SAMPLE standard deviation (divide by n - 1), so one seed gives NaN.
    """
    grouped = df.groupby(["model", "dataset"])
    out = grouped.size().rename("n_seeds").to_frame()
    for m in metrics:
        out[f"{m}_mean"] = grouped[m].mean()
        out[f"{m}_std"] = grouped[m].std()
    return out.reset_index()


def rank_table(summary, metric="balanced_acc", higher_is_better=True):
    """Models down, datasets across: the rank of each model inside each dataset (1 = best)."""
    table = summary.pivot(index="model", columns="dataset", values=f"{metric}_mean")
    missing = [(m, d) for m in table.index for d in table.columns if pd.isna(table.loc[m, d])]
    if missing:
        # A model missing on one dataset cannot be ranked there: say so, never drop it.
        raise ValueError(f"missing (model, dataset) cells: {missing}")
    # method="average": tied models share the mean of the ranks they cover (2 and 3 -> 2.5).
    return table.rank(axis=0, ascending=not higher_is_better, method="average")


# ---- Friedman test ----------------------------------------------------------------

def chi2_sf(x, df):
    """P(chi-square with df degrees of freedom > x), written by hand (no scipy).

    It is the regularised upper incomplete gamma function Q(df/2, x/2), computed
    the Numerical Recipes way: a series when x is small, a continued fraction otherwise.
    """
    if df <= 0:
        raise ValueError("df must be positive")
    if x <= 0:
        return 1.0
    a, x = df / 2.0, x / 2.0
    log_front = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1.0:                      # series for the lower part P(a, x); Q = 1 - P
        term = total = 1.0 / a
        n = a
        for _ in range(1000):
            n += 1.0
            term *= x / n
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return max(0.0, 1.0 - total * math.exp(log_front))
    tiny = 1e-300                        # continued fraction for Q(a, x), modified Lentz
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return math.exp(log_front) * h


def friedman_test(ranks):
    """Friedman test on a models x datasets rank table (with the tie correction).

    Returns {"statistic", "df", "p_value", "n_models", "n_datasets", "average_ranks"};
    average_ranks is sorted best (lowest) first.
    """
    r = np.asarray(ranks, dtype=float)
    k, n = r.shape
    if k < 2 or n < 2 or np.isnan(r).any():
        raise ValueError("need at least 2 models and 2 datasets with every cell filled")
    average = r.mean(axis=1)
    chi2 = 12.0 * n / (k * (k + 1)) * ((average - (k + 1) / 2.0) ** 2).sum()
    # Tie correction: t = size of each group of equal ranks inside one dataset.
    # (Different tie groups always get different average ranks, so counting equal
    # values finds them.)
    ties = 0.0
    for j in range(n):
        _, t = np.unique(r[:, j], return_counts=True)
        ties += float((t ** 3 - t).sum())
    correction = 1.0 - ties / (n * (k ** 3 - k))
    # ponytail: chi-square p-value only; add Iman-Davenport F (needs the incomplete beta
    # function) if the owner wants the less conservative test.
    if correction <= 0:                  # every model tied on every dataset
        statistic, p_value = 0.0, 1.0
    else:
        statistic = chi2 / correction
        p_value = chi2_sf(statistic, k - 1)
    average_ranks = pd.Series(average, index=ranks.index)
    return {"statistic": float(statistic), "df": k - 1, "p_value": float(p_value),
            "n_models": k, "n_datasets": n,
            "average_ranks": average_ranks.sort_values(kind="stable")}


# ---- Nemenyi post-hoc test and the critical difference ---------------------------

def nemenyi_q(k, alpha=0.05):
    """q_alpha for k models, from the table (Demšar 2006, Table 5)."""
    if alpha not in Q_ALPHA:
        raise ValueError(f"alpha must be one of {sorted(Q_ALPHA)}, got {alpha}")
    if k not in Q_ALPHA[alpha]:
        raise ValueError(f"the q table covers 2 to 10 models, got k={k}")
    return Q_ALPHA[alpha][k]


def critical_difference(k, n_datasets, alpha=0.05):
    """CD = q_alpha * sqrt(k * (k + 1) / (6 * N)) (plan, Appendix C)."""
    return nemenyi_q(k, alpha) * math.sqrt(k * (k + 1) / (6 * n_datasets))


def cliques(avg_ranks, cd):
    """Groups of 2+ models NOT significantly different (the bars of the CD diagram).

    A difference of at least CD counts as significant (Demšar's wording), so a
    group is a run of models whose ranks spread by less than CD. Only the
    largest groups are kept: a group inside an earlier one is skipped.
    """
    names, r = list(avg_ranks.index), list(avg_ranks.values)   # sorted best first
    groups, last_end = [], -1
    for i in range(len(r)):
        j = i
        while j + 1 < len(r) and r[j + 1] - r[i] < cd:
            j += 1
        if j > i and j > last_end:       # skip singletons and groups inside an earlier group
            groups.append(names[i:j + 1])
            last_end = j
    return groups


# ---- Figures ---------------------------------------------------------------------------

def _pyplot():
    """matplotlib.pyplot, switched to Agg only on a machine with no display."""
    import os
    import matplotlib
    # Headless machines (Kaggle, the tests) need Agg; but do NOT switch away from a
    # backend that can already display inline or on screen (same rule as abstain.py).
    backend = matplotlib.get_backend().lower()
    if ("agg" not in backend and "inline" not in backend
            and not os.environ.get("DISPLAY")):
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _save(fig, save_path):
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)


def plot_cd_diagram(avg_ranks, cd, groups, title="", save_path=None):
    """Critical difference diagram, drawn by hand (Demšar 2006, Figure 1 style).

    A rank axis from 1 to k, each model at its average rank, the CD length at the
    top left, and one thick bar under the axis for each group of models that are
    not significantly different.
    """
    plt = _pyplot()
    names, r = list(avg_ranks.index), [float(v) for v in avg_ranks.values]
    k = len(names)
    fig, ax = plt.subplots(figsize=(8, 3 + 0.2 * len(groups)))
    ax.axis("off")   # we draw the axis ourselves

    # The rank axis at y = 0, ticks at the whole numbers.
    ax.plot([1, k], [0, 0], color="black", lw=1)
    for t in range(1, k + 1):
        ax.plot([t, t], [0, 0.06], color="black", lw=1)
        ax.text(t, 0.1, str(t), ha="center", va="bottom", fontsize=9)

    # Each model: a dot on the axis, its name above or below (alternating, so
    # neighbours do not overlap).
    ax.scatter(r, [0] * k, color="black", zorder=3, s=20)
    for i, (name, rank) in enumerate(zip(names, r)):
        if i % 2 == 0:
            ax.text(rank, 0.5, f"{name}\n{rank:.2f}", ha="center", va="bottom", fontsize=8)
        else:
            ax.text(rank, -0.25, f"{rank:.2f}\n{name}", ha="center", va="top", fontsize=8)

    # The CD length, as a segment at the top left.
    ax.plot([1, 1 + cd], [1.25, 1.25], color="black", lw=2)
    ax.text(1 + cd / 2, 1.32, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=9)

    # One thick bar per group of models that are not significantly different.
    for g, group in enumerate(groups):
        y = -0.95 - 0.2 * g
        ax.plot([avg_ranks[group].min(), avg_ranks[group].max()], [y, y],
                color="black", lw=4, solid_capstyle="round")
    bottom = -0.95 - 0.2 * len(groups)
    ax.text((1 + k) / 2, bottom, "average rank (1 = best)", ha="center", va="top", fontsize=9)

    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(bottom - 0.3, 1.6)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_rank_chart(ranks, save_path=None):
    """Heatmap: models down, datasets across (plus an average column), coloured by rank."""
    plt = _pyplot()
    table = ranks.copy()
    table["average"] = ranks.mean(axis=1)
    table = table.sort_values("average", kind="stable")   # best model on top
    k = len(table)
    fig, ax = plt.subplots(figsize=(1.1 * table.shape[1] + 3, 0.5 * k + 1.8))
    image = ax.imshow(table.values, cmap="viridis_r", vmin=1, vmax=k, aspect="auto")
    ax.set_xticks(range(table.shape[1]))
    ax.set_xticklabels(table.columns, rotation=30, ha="right")
    ax.set_yticks(range(k))
    ax.set_yticklabels(table.index)
    for i in range(k):
        for j in range(table.shape[1]):
            value = table.iat[i, j]
            # Dark text on the light (good) cells, white text on the dark ones.
            ax.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=8,
                    color="black" if value <= (k + 1) / 2 else "white")
    fig.colorbar(image, ax=ax, label="rank (1 = best)")
    ax.set_title("Rank of each model on each dataset (1 = best)")
    fig.tight_layout()
    _save(fig, save_path)
    return fig


# ---- Tables and the whole pipeline --------------------------------------------------

def write_tables(summary, ranks, metric, out_dir):
    """Write results_table.csv (full summary) and results_table_<metric>.md. Returns both paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "results_table.csv"
    summary.to_csv(csv_path, index=False, lineterminator="\n")

    # Markdown by hand (DataFrame.to_markdown needs the tabulate package).
    average = ranks.mean(axis=1).sort_values(kind="stable")
    datasets = list(ranks.columns)
    cells = summary.set_index(["model", "dataset"])
    lines = ["| model | " + " | ".join(datasets) + " | avg rank |",
             "|---" * (len(datasets) + 2) + "|"]
    for model in average.index:
        row = [f"{cells.loc[(model, d), f'{metric}_mean']:.3f} ± "
               f"{cells.loc[(model, d), f'{metric}_std']:.3f}" for d in datasets]
        lines.append(f"| {model} | " + " | ".join(row) + f" | {average[model]:.2f} |")
    md_path = out_dir / f"results_table_{metric}.md"
    with open(md_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    return [csv_path, md_path]


def run_statistics(path=METRICS_CSV, metric="balanced_acc", alpha=0.05, out_dir=None,
                   fraction=1.0, size=28):
    """The whole of Baton 7.3: tables, ranks, Friedman, Nemenyi/CD and the two figures."""
    out_dir = RESULTS_DIR / "figures" if out_dir is None else Path(out_dir)
    summary = summary_table(load_metrics(path, fraction, size))
    ranks = rank_table(summary, metric)
    friedman = friedman_test(ranks)
    average = friedman["average_ranks"]
    cd = critical_difference(friedman["n_models"], friedman["n_datasets"], alpha)
    significant = bool(friedman["p_value"] < alpha)
    # The post-hoc test only runs after a significant Friedman test. If the
    # Friedman test finds no difference, one bar joins every model.
    groups = cliques(average, cd) if significant else [list(average.index)]

    files = write_tables(summary, ranks, metric, out_dir)
    plt = _pyplot()
    rank_png = out_dir / f"rank_chart_{metric}.png"
    cd_png = out_dir / f"cd_diagram_{metric}.png"
    plt.close(plot_rank_chart(ranks, save_path=rank_png))
    title = f"{metric}: Friedman p = {friedman['p_value']:.3g}, alpha = {alpha}"
    plt.close(plot_cd_diagram(average, cd, groups, title=title, save_path=cd_png))
    return {"summary": summary, "ranks": ranks, "friedman": friedman, "cd": cd,
            "alpha": alpha, "significant": significant, "groups": groups,
            "files": files + [rank_png, cd_png]}


# ---- Self-check ------------------------------------------------------------------------

if __name__ == "__main__":
    import tempfile

    from src.models import REGISTRY
    from src.utils import append_result

    # 1. Hand-written chi-square survival function against scipy's value.
    assert abs(chi2_sf(7.3, 5) - 0.19926778992124214) < 1e-12
    print("chi2_sf(7.3, 5) =", chi2_sf(7.3, 5))

    # 2. Friedman test on a hand example: 3 models, 4 datasets -> statistic 6.5.
    hand = pd.DataFrame([[1, 1, 1, 1], [2, 2, 3, 2], [3, 3, 2, 3]], index=["A", "B", "C"])
    result = friedman_test(hand)
    assert abs(result["statistic"] - 6.5) < 1e-12
    assert abs(result["p_value"] - math.exp(-3.25)) < 1e-12
    print("Friedman hand example: statistic", result["statistic"], "p", round(result["p_value"], 6))

    # 3. CD for 6 models on 6 datasets.
    cd_05 = critical_difference(6, 6, 0.05)
    assert abs(cd_05 - 3.0783518) < 1e-6
    print(f"CD (k=6, N=6, alpha=0.05) = {cd_05:.4f}")

    # 4. The whole pipeline on a synthetic metrics.csv, all inside a temp folder.
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "metrics.csv"
        for i, model in enumerate(REGISTRY):
            for d in range(1, 7):
                for seed in range(3):
                    score = 0.6 + 0.04 * i + rng.normal(0, 0.01)
                    append_result({"model": model, "dataset": f"synthetic_{d}", "seed": seed,
                                   "fraction": 1.0, "size": 28, "epochs": 1, "best_epoch": 1,
                                   "acc": score, "auc": score, "macro_f1": score,
                                   "balanced_acc": score, "train_seconds": 1.0,
                                   "timestamp": "synthetic", "git_commit": "synthetic",
                                   "device": "synthetic"}, csv_path)
        out = run_statistics(csv_path, out_dir=Path(tmp) / "figures")
        assert all(f.exists() for f in out["files"]) and len(out["files"]) == 4
        print("average ranks:", out["friedman"]["average_ranks"].round(2).to_dict())
        print(f"Friedman p = {out['friedman']['p_value']:.2g}, CD = {out['cd']:.3f}, "
              f"groups = {out['groups']}")

    print("aggregate self-check OK")
