"""Abstention layer (Part B, Baton 6.2): refuse to answer when unsure.

The model always picks one of its classes, even on a photo or a blank square
(it has no "none of these" option). This layer adds that option: score every
case, answer the confident ones, and DEFER the rest to a clinician.

Everything here works on plain numpy arrays (softmax probabilities, predicted
labels, confidence scores), so the website and notebooks can use it on the
CPU with no model or GPU around. Retrieval (Baton 7, Nitin) is not needed:
if neighbour votes exist they can be mixed in, otherwise the model's own
confidence is used alone.

Headline outputs (plan, Baton 6.2):
- the risk-coverage curve: as we refuse more cases, how good is the model
  on the cases it still answers?
- the operating threshold, picked on the VALIDATION split only;
- selective accuracy at 80%, 85% and 90% coverage on the test split.
"""
import numpy as np


def _check(y_true, y_pred, scores):
    """Make the three inputs flat arrays of the same length, or raise."""
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if len(y_true) == 0:
        raise ValueError("no cases given")
    if not (len(y_true) == len(y_pred) == len(scores)):
        raise ValueError("y_true, y_pred and scores must have the same length")
    return y_true, y_pred, scores


def confidence_margin(probs):
    """Softmax margin: P(top class) - P(runner-up). 1.0 = sure, 0.0 = torn."""
    probs = np.asarray(probs, dtype=float)
    if probs.ndim != 2 or probs.shape[1] < 2:
        raise ValueError("probs must be (n_samples, n_classes) with >= 2 classes")
    top2 = np.sort(probs, axis=1)[:, ::-1]     # rows sorted, best first
    return np.clip(top2[:, 0] - top2[:, 1], 0.0, 1.0)


def predictive_entropy(probs):
    """Normalised predictive entropy: 1.0 = uniform guess, 0.0 = one-hot sure."""
    probs = np.asarray(probs, dtype=float)
    if probs.ndim != 2 or probs.shape[1] < 2:
        raise ValueError("probs must be (n_samples, n_classes) with >= 2 classes")
    p = np.clip(probs, 1e-12, 1.0)             # log needs strictly positive values
    raw = -(p * np.log(p)).sum(axis=1)
    return raw / np.log(probs.shape[1])        # divide by ln(C) -> [0, 1]


def confidence_scores(probs, method="margin"):
    """One confidence number per case, HIGHER = more confident.

    method="margin"  -> softmax margin (our default, plan Baton 6.2).
    method="entropy" -> 1 - normalised entropy (entropy itself is a doubt
                        score, so we flip it to keep the same direction).
    """
    if method == "margin":
        return confidence_margin(probs)
    if method == "entropy":
        return 1.0 - predictive_entropy(probs)
    raise ValueError(f"Unknown method: {method!r} (use 'margin' or 'entropy')")


def neighbour_vote_agreement(predicted, neighbour_labels):
    """Agreement between the model's answer and the retrieved neighbours' vote.

    predicted: (n,) labels the model chose.
    neighbour_labels: (n, k) labels of the k retrieved training cases, or
        None when retrieval (Baton 7) is not wired in yet -> we return 1.0
        everywhere, i.e. the neighbours neither add nor remove confidence.
    Returns: (n,) fraction of neighbours that agree with the model, in [0, 1].
    """
    predicted = np.asarray(predicted).reshape(-1)
    if neighbour_labels is None:
        return np.ones(len(predicted))
    votes = np.asarray(neighbour_labels)
    if votes.ndim == 1:
        votes = votes.reshape(len(predicted), -1)
    if len(votes) != len(predicted):
        raise ValueError("one row of neighbour labels per prediction, please")
    return (votes == predicted[:, None]).mean(axis=1)


def combined_confidence(model_scores, agreement, weight=0.5):
    """Mix model confidence with the neighbours' vote.

    weight in [0, 1]: how much the MODEL score counts; the rest is the
    neighbour agreement. Both inputs must already be in [0, 1].
    """
    model_scores = np.asarray(model_scores, dtype=float).reshape(-1)
    agreement = np.asarray(agreement, dtype=float).reshape(-1)
    if len(model_scores) != len(agreement):
        raise ValueError("model_scores and agreement must have the same length")
    if not 0.0 <= weight <= 1.0:
        raise ValueError("weight must be in [0, 1]")
    return weight * model_scores + (1.0 - weight) * agreement


def _answer_order(y_true, y_pred, scores):
    y_true, y_pred, scores = _check(y_true, y_pred, scores)
    # 'stable' keeps tied scores in input order, so the same input always
    # gives the same curve. Within a block of tied scores the curve still
    # depends on that input order (it is not averaged over the ties).
    return y_true, y_pred, np.argsort(-scores, kind="stable")


def risk_coverage_curve(y_true, y_pred, scores):
    """The risk-coverage curve.

    Sort the cases by confidence (best first) and look at the error rate of
    the first k cases, for every k. coverage = k / n, risk = error rate on
    the answered cases. A good abstainer: risk stays low until coverage is
    pushed high.
    Returns (coverages, risks), both length n, coverages from 1/n to 1.
    """
    y_true, y_pred, order = _answer_order(y_true, y_pred, scores)
    errors = (y_true != y_pred)[order].astype(float)
    n = len(errors)
    risks = np.cumsum(errors) / np.arange(1, n + 1)
    coverages = np.arange(1, n + 1) / n
    return coverages, risks


def _round_half_up(x):
    """Nearest whole number, halves UP (8.5 -> 9).

    Python's round() sends halves to the even neighbour (round(8.5) == 8), so
    85% of 10 cases answered only 8 (80%). The 1e-9 absorbs float error that
    lands a product just below a half.
    """
    return int(np.floor(x + 0.5 + 1e-9))


def selective_accuracy(y_true, y_pred, scores, coverage):
    """Accuracy on the most confident `coverage` fraction of cases.

    Returns (accuracy, n_answered). The deferred cases are simply not counted:
    that is the whole point of selective classification. `coverage` must be
    in (0, 1] - the same rule validation_threshold() applies (audit fix D-06).
    """
    if not 0 < coverage <= 1.0:
        raise ValueError(f"coverage must be in (0, 1], got {coverage}")
    y_true, y_pred, order = _answer_order(y_true, y_pred, scores)
    n = len(y_true)
    k = max(1, min(n, _round_half_up(coverage * n)))
    answered = order[:k]
    correct = float((y_true[answered] == y_pred[answered]).mean())
    return correct, k


def validation_threshold(scores_val, target_coverage):
    """Pick the confidence threshold on the VALIDATION split (never on test).

    The threshold is the score of the last case we would still answer if we
    wanted to answer `target_coverage` of the validation set. On the test
    split the achieved coverage can differ a little (ties, different
    distribution) - we always REPORT the achieved one instead of pretending.
    """
    scores_val = np.asarray(scores_val, dtype=float).reshape(-1)
    if not 0 < target_coverage <= 1.0:
        raise ValueError("target_coverage must be in (0, 1]")
    n = len(scores_val)
    if n == 0:
        raise ValueError("scores_val is empty: nothing to pick a threshold from")
    k = max(1, min(n, _round_half_up(target_coverage * n)))
    sorted_desc = np.sort(scores_val)[::-1]
    return float(sorted_desc[k - 1])


def apply_threshold(y_true, y_pred, scores, threshold):
    """Answer every case with score >= threshold, defer the rest.

    Returns a dict with the achieved coverage and selective accuracy, plus
    how the deferred cases would have done (the honest cost of abstaining).
    """
    y_true, y_pred, scores = _check(y_true, y_pred, scores)
    answered = scores >= threshold
    n = len(y_true)
    n_answered = int(answered.sum())
    if n_answered == 0:
        return {"threshold": float(threshold), "n_total": n,
                "n_answered": 0, "n_deferred": n, "coverage": 0.0,
                "selective_accuracy": float("nan"),
                "accuracy_on_deferred": float((y_true == y_pred).mean())}
    acc_answered = float((y_true[answered] == y_pred[answered]).mean())
    # All-answered edge (audit fix F-01): when EVERY case is answered the
    # deferred set is empty, so its accuracy is UNDEFINED, not 0. NaN is the
    # same convention the zero-answered branch above uses for
    # selective_accuracy. Computing it anyway makes numpy warn about the mean
    # of an empty slice and invent a NaN behind our back.
    if n_answered < n:
        acc_deferred = float((y_true[~answered] == y_pred[~answered]).mean())
    else:
        acc_deferred = float("nan")   # nobody was deferred: nothing to measure
    return {"threshold": float(threshold), "n_total": n,
            "n_answered": n_answered, "n_deferred": n - n_answered,
            "coverage": n_answered / n, "selective_accuracy": acc_answered,
            "accuracy_on_deferred": acc_deferred}


def abstain_report(y_true_test, y_pred_test, scores_test,
                   y_true_val=None, y_pred_val=None, scores_val=None,
                   coverages=(0.8, 0.85, 0.9)):
    """Everything the plan asks for in one dict (Baton 6.2).

    The thresholds come from the VALIDATION split when it is given, otherwise
    from the test scores themselves (demo use only - say so in the report).
    For every target coverage: the threshold, the coverage actually reached
    on test, and the selective accuracy there. Plus the full curve and the
    plain overall accuracy (coverage 1.0) for comparison.
    """
    report = {}
    y_true_t, y_pred_t, scores_t = _check(y_true_test, y_pred_test, scores_test)
    report["overall_accuracy"] = float((y_true_t == y_pred_t).mean())
    report["n_test"] = len(y_true_t)

    # Validation arguments are all-or-nothing: labels without scores would
    # silently fall back to a test-split threshold, which the plan forbids
    # for real results (audit fix D-07).
    val_args = (y_true_val, y_pred_val, scores_val)
    if any(a is not None for a in val_args) and not all(a is not None
                                                        for a in val_args):
        raise ValueError(
            "pass ALL of y_true_val, y_pred_val and scores_val, or none of "
            "them - partial validation arguments would silently fall back "
            "to a test-split threshold")

    use_val = scores_val is not None
    if use_val:
        y_true_v, y_pred_v, scores_v = _check(y_true_val, y_pred_val, scores_val)
    report["threshold_source"] = "validation" if use_val else "test (demo only)"

    operating = {}
    for target in coverages:
        if not 0 < target <= 1.0:
            raise ValueError(f"coverages must be in (0, 1], got {target}")
        threshold = (validation_threshold(scores_v, target) if use_val
                     else validation_threshold(scores_t, target))
        operating[f"{target:.2f}"] = apply_threshold(
            y_true_t, y_pred_t, scores_t, threshold)
    report["operating_points"] = operating

    coverages_curve, risks = risk_coverage_curve(y_true_t, y_pred_t, scores_t)
    report["curve"] = {"coverage": coverages_curve, "risk": risks}
    return report


def plot_risk_coverage(report, save_path=None):
    """Draw the risk-coverage curve (and mark the operating points)."""
    import os
    import matplotlib
    # Headless machines (Kaggle, this repo's tests) need Agg; but do NOT
    # switch away from a backend that can already display inline or on
    # screen - switching mid-session kills interactive plots (audit D-10).
    backend = matplotlib.get_backend().lower()
    if ("agg" not in backend and "inline" not in backend
            and not os.environ.get("DISPLAY")):
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curve = report["curve"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(curve["coverage"], curve["risk"], lw=2)
    for label, point in report.get("operating_points", {}).items():
        ax.scatter([point["coverage"]], [1 - point["selective_accuracy"]],
                   zorder=3)
        ax.annotate(f"{label}\nacc={point['selective_accuracy']:.3f}",
                    (point["coverage"], 1 - point["selective_accuracy"]),
                    fontsize=8, ha="center", va="bottom")
    ax.set_xlabel("Coverage (fraction of cases answered)")
    ax.set_ylabel("Risk (error rate on answered cases)")
    ax.set_title("Risk-coverage curve")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if save_path:
        from pathlib import Path
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    return fig
