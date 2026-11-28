"""High-recall selection metrics and the frozen operating threshold (T08E).

See docs/tuning_metrics.md. The positive class is feasible. Scores are
classification logits (boundary: (F - log nu_b)/T), and a sample is accepted
when score > tau (strict). Every threshold here is the largest positive score
strictly below a chosen order statistic, so ties between positive scores never
push the realized false-negative count above the allowance. This module
imports no model backend.
"""
from __future__ import annotations

import math

import numpy as np

DEFAULT_RECALL_TARGET = 0.99
DEFAULT_THRESHOLD_DELTA = 0.05
# Region cells: k below/above 1, crossed with validation quantiles of log(gamma).
DEFAULT_GAMMA_BINS = 4
DEFAULT_MIN_CELL_POSITIVES = 200


def validate_recall_target(r) -> None:
    if isinstance(r, bool) or not isinstance(r, (int, float)) or not 0 < r < 1:
        raise ValueError("recall_target must be in (0, 1).")


def validate_threshold_delta(delta) -> None:
    if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not 0 < delta < 1:
        raise ValueError("threshold_delta must be in (0, 1).")


def logits_from_probabilities(probabilities) -> np.ndarray:
    """Fallback ranking scores when logits are unavailable; saturated values become +/-inf."""
    p = np.asarray(probabilities, dtype=np.float64)
    with np.errstate(divide="ignore"):
        return np.log(p) - np.log1p(-p)


def allowed_misses(recall_target, n_pos) -> int:
    """floor((1 - r) * n_pos), robust to binary rounding of (1 - r)."""
    return int(math.floor(round((1 - recall_target) * n_pos, 9)))


def _sorted_classes(y, scores):
    y = np.asarray(y)
    s = np.asarray(scores, dtype=np.float64)
    if y.shape != s.shape or y.ndim != 1:
        raise ValueError("Labels and scores must be aligned vectors.")
    if np.isnan(s).any():
        raise ValueError("Scores must not be NaN.")
    return np.sort(s[y == 1]), np.sort(s[y == 0])


def _thresholds(pos_sorted, misses):
    """Threshold allowing at most `misses` false negatives, and the false negatives it produces.

    tau = the largest positive score strictly below the (misses+1)-th smallest
    one; below every positive when there is none.
    """
    misses = np.asarray(misses)
    fn = np.searchsorted(pos_sorted, pos_sorted[misses], side="left")
    below_all = np.nextafter(pos_sorted[0], -np.inf)
    tau = np.where(fn > 0, pos_sorted[np.maximum(fn - 1, 0)], below_all)
    return tau, fn


def high_recall_metrics(y, scores, recall_target=DEFAULT_RECALL_TARGET) -> dict:
    """Return D (tnr_at_recall), E (pauc_recall), tau_r and its validation TPR.

    D = TNR(tau_r), with tau_r the order-statistic threshold allowing
    m = floor((1-r) n_pos) misses. E integrates TNR(tau(t)) over recall
    t in [r, 1] for the step ROC curve and divides by (1 - r); tau(t) allows
    floor((1-t) n_pos) misses, so E = [sum_{i<m} TNR_i / n_pos
    + ((1-r) - m/n_pos) TNR_m] / (1-r), where TNR_i allows i misses.
    """
    validate_recall_target(recall_target)
    nan = float("nan")
    out = {"recall_target": float(recall_target), "tnr_at_recall": nan, "pauc_recall": nan,
           "recall_threshold": nan, "tpr_at_threshold": nan}
    pos, neg = _sorted_classes(y, scores)
    if not pos.size or not neg.size:
        return out
    n_pos = pos.size
    m = allowed_misses(recall_target, n_pos)
    tau, fn = _thresholds(pos, np.arange(m + 1))
    tnr = np.searchsorted(neg, tau, side="right") / neg.size
    width = 1 - recall_target
    pauc = (tnr[:m].sum() / n_pos + (width - m / n_pos) * tnr[m]) / width
    out.update(tnr_at_recall=float(tnr[m]), pauc_recall=float(pauc), recall_threshold=float(tau[m]),
               tpr_at_threshold=float(1 - fn[m] / n_pos))
    return out


def order_statistic_index(n_pos, recall_target=DEFAULT_RECALL_TARGET, delta=DEFAULT_THRESHOLD_DELTA) -> int:
    """Largest k with BetaInv(1 - delta; k, n_pos + 1 - k) <= 1 - r, or 0 if none.

    With tau = s_(k), the miss rate on new feasible samples is
    Beta(k, n_pos + 1 - k) for exchangeable continuous scores, so recall >= r
    holds with probability at least 1 - delta. The quantile increases with k.
    """
    from scipy.stats import beta
    validate_recall_target(recall_target)
    validate_threshold_delta(delta)
    bound = 1 - recall_target
    lo, hi = 0, n_pos  # beta.ppf(1-delta, k, n+1-k) <= bound holds for k <= lo
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if beta.ppf(1 - delta, mid, n_pos + 1 - mid) <= bound:
            lo = mid
        else:
            hi = mid - 1
    return lo


def frozen_threshold(y, scores, recall_target=DEFAULT_RECALL_TARGET, delta=DEFAULT_THRESHOLD_DELTA) -> dict:
    """Deployment threshold with a (1 - delta) confidence guarantee of recall >= r."""
    from scipy.stats import beta
    pos, neg = _sorted_classes(y, scores)
    if not pos.size or not neg.size:
        raise ValueError("A frozen threshold needs both classes.")
    n_pos = pos.size
    k = min(order_statistic_index(n_pos, recall_target, delta), n_pos - 1)
    # k = 0: accept every validation positive; the bound is then that of tau = s_(1).
    tau, fn = _thresholds(pos, np.array([k]))
    tau, fn = float(tau[0]), int(fn[0])
    kb = max(k, 1)
    return {
        "tau": tau, "k": k, "recall_target": float(recall_target), "delta": float(delta), "n_pos": int(n_pos),
        "n_neg": int(neg.size), "miss_rate_upper_bound": float(beta.ppf(1 - delta, kb, n_pos + 1 - kb)),
        "effective_recall_target": float(1 - k / n_pos), "guarantee_met": bool(k > 0),
        "val_tpr": float(1 - fn / n_pos), "val_tnr": float(np.searchsorted(neg, tau, side="right") / neg.size),
        "rule": "accept when logit > tau (strict); tau = largest positive score below the (k+1)-th smallest",
    }


def region_coordinates(features, feature_names):
    """(gamma, k) for every row from any formulation's unscaled features."""
    names = list(feature_names)
    features = np.asarray(features, dtype=np.float64)
    if "k" not in names:
        raise ValueError("Region cells need k among the features.")
    k = features[:, names.index("k")]
    if "gamma" in names:
        gamma = features[:, names.index("gamma")]
    elif {"g", "f"} <= set(names):
        gamma = features[:, names.index("g")] / features[:, names.index("f")]
    else:
        raise ValueError("Region cells need gamma, or g and f, among the features.")
    return gamma, k


def regional_recall(y, scores, gamma, k, tau, *, gamma_bins=DEFAULT_GAMMA_BINS,
                    min_positives=DEFAULT_MIN_CELL_POSITIVES) -> dict:
    """Recall per (k < 1 | k >= 1) x log-gamma quantile cell at threshold tau.

    Quantile edges come from the rows supplied (the validation split), so they
    are identical across trials of one search. Cells with fewer than
    `min_positives` positives are reported but excluded from the worst cell.
    """
    y = np.asarray(y)
    s = np.asarray(scores, dtype=np.float64)
    log_gamma = np.log(np.asarray(gamma, dtype=np.float64))
    k = np.asarray(k, dtype=np.float64)
    edges = np.quantile(log_gamma, np.linspace(0, 1, gamma_bins + 1))
    gamma_bin = np.clip(np.searchsorted(edges, log_gamma, side="right") - 1, 0, gamma_bins - 1)
    cells = []
    for regime, mask_k in (("k<1", k < 1), ("k>=1", k >= 1)):
        for b in range(gamma_bins):
            mask = mask_k & (gamma_bin == b)
            pos = mask & (y == 1)
            n_pos = int(pos.sum())
            cells.append({"k_regime": regime, "log_gamma_bin": b,
                          "log_gamma_range": [float(edges[b]), float(edges[b + 1])],
                          "n": int(mask.sum()), "n_pos": n_pos,
                          "recall": float((s[pos] > tau).mean()) if n_pos else float("nan"),
                          "used_for_worst": n_pos >= min_positives})
    usable = [cell for cell in cells if cell["used_for_worst"]]
    worst = min(usable, key=lambda cell: cell["recall"]) if usable else None
    return {"tau": float(tau), "gamma_bins": gamma_bins, "min_positives": min_positives,
            "worst_cell_recall": worst["recall"] if worst else float("nan"),
            "worst_cell": None if worst is None else {key: worst[key] for key in ("k_regime", "log_gamma_bin")},
            "cells": cells}


def operating_point_report(split, logits, *, recall_target=DEFAULT_RECALL_TARGET,
                           delta=DEFAULT_THRESHOLD_DELTA) -> dict:
    """Validation operating points for one model: tau_r, the frozen tau and regional recall at both."""
    y = np.asarray(split.labels)
    logits = np.asarray(logits, dtype=np.float64)
    gamma, k = region_coordinates(split.features, split.feature_names)
    selection = high_recall_metrics(y, logits, recall_target)
    frozen = frozen_threshold(y, logits, recall_target, delta)
    return {
        "score": "classification logit (boundary: (F - log nu_b)/T; margin offset = T * tau)",
        "selection_threshold": selection,
        "frozen_threshold": frozen,
        "regional_recall_at_selection_threshold": regional_recall(y, logits, gamma, k,
                                                                  selection["recall_threshold"]),
        "regional_recall_at_frozen_threshold": regional_recall(y, logits, gamma, k, frozen["tau"]),
    }


OPERATING_POINT_FILENAME = "operating_point.json"


def save_operating_point(outdir, report) -> None:
    """Write metrics/operating_point.json in a run directory."""
    import json
    from pathlib import Path
    path = Path(outdir) / "metrics" / OPERATING_POINT_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
