# -*- coding: utf-8 -*-
"""Calibration metrics: ECE, Brier score, reliability bins.

These answer two separate questions:

  ranking       — do higher-confidence answers tend to be more correct?
  calibration   — does a stated 0.9 mean 90% correct?

They are computed independently because a signal can rank well and still be
badly calibrated (or vice versa).
"""


def bins(confidences, correct, n_bins=5):
    """Group samples into confidence bins and report empirical accuracy."""
    rows = []
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        idx = [j for j, c in enumerate(confidences) if lo <= c < hi or (i == n_bins - 1 and c == 1.0)]
        if not idx:
            rows.append({"range": (round(lo, 2), round(hi, 2)),
                         "n": 0, "mean_conf": None, "accuracy": None})
            continue
        mean_conf = sum(confidences[j] for j in idx) / len(idx)
        acc = sum(correct[j] for j in idx) / len(idx)
        rows.append({"range": (round(lo, 2), round(hi, 2)),
                     "n": len(idx), "mean_conf": round(mean_conf, 3),
                     "accuracy": round(acc, 3)})
    return rows


def ece(confidences, correct, n_bins=5):
    """Expected Calibration Error (weighted average of bin gaps)."""
    if not confidences:
        return 0.0
    total = len(confidences)
    err = 0.0
    for row in bins(confidences, correct, n_bins):
        if not row["n"]:
            continue
        gap = abs(row["accuracy"] - row["mean_conf"])
        err += gap * row["n"] / total
    return round(err, 4)


def brier(confidences, correct):
    """Brier score: mean squared error between confidence and outcome."""
    if not confidences:
        return 0.0
    return round(sum((c - y) ** 2 for c, y in zip(confidences, correct))
                 / len(confidences), 4)


def discrimination(confidences, correct, threshold=0.8):
    """How well confidence separates correct from incorrect answers.

    Returns the accuracy gap between the high-confidence and low-confidence
    groups, plus the coverage of the high group.
    """
    high = [j for j, c in enumerate(confidences) if c >= threshold]
    low = [j for j, c in enumerate(confidences) if c < threshold]
    if not high or not low:
        return {"high_acc": None, "low_acc": None, "gap": None,
                "high_coverage": len(high) / max(1, len(confidences))}
    high_acc = sum(correct[j] for j in high) / len(high)
    low_acc = sum(correct[j] for j in low) / len(low)
    return {
        "high_acc": round(high_acc, 3),
        "low_acc": round(low_acc, 3),
        "gap": round(high_acc - low_acc, 3),
        "high_coverage": round(len(high) / len(confidences), 3),
    }
