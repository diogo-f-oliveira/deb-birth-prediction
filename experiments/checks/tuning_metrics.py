"""Direct checks of the T08E high-recall metrics and frozen threshold.

    python -m experiments.checks.tuning_metrics [--search-dir results/tune/<gp search> --search-dir ...]

Without arguments, checks the metric definitions on hand-computable and
random examples. With search directories (from tiny tune_gp/tune_nn runs),
also reloads each selected trial and checks its saved operating point.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

from src.debbirth.evaluate.operating_point import (frozen_threshold, high_recall_metrics,
                                                   order_statistic_index)


def brute_force(y, s, r, grid=20001):
    """D and E from the definitions: sup-free 'highest order-statistic threshold' with TPR >= t."""
    pos, neg = np.sort(s[y == 1]), np.sort(s[y == 0])
    candidates = np.concatenate([[np.nextafter(pos[0], -np.inf)], np.unique(pos)])

    def tnr_for(t):
        tpr = np.array([(pos > c).mean() for c in candidates])
        c = candidates[tpr >= t - 1e-12].max()
        return (neg <= c).mean()

    # Midpoint rule on [r, 1]; the integrand is a step function with steps at j/n_pos.
    ts = r + (np.arange(grid) + 0.5) * (1 - r) / grid
    return tnr_for(r), float(np.mean([tnr_for(t) for t in ts]))


def check_definitions():
    # Hand example: 10 positives 1..10, negatives 0.5, 1.5, 2.5, 11; r = 0.8 allows 2 misses.
    y = np.array([1] * 10 + [0] * 4)
    s = np.array(list(range(1, 11)) + [0.5, 1.5, 2.5, 11.0], dtype=float)
    out = high_recall_metrics(y, s, 0.8)
    assert out["recall_threshold"] == 2.0 and out["tpr_at_threshold"] == 0.8, out
    assert out["tnr_at_recall"] == 0.5, out
    # E = [(TNR_0 + TNR_1)/10 + (0.2 - 2/10) TNR_2] / 0.2 = (0.25 + 0.25)/10/0.2 = 0.25
    assert abs(out["pauc_recall"] - 0.25) < 1e-12, out
    print("hand example: D=0.5, E=0.25, tau=2, TPR=0.8  OK")

    rng = np.random.default_rng(0)
    for trial in range(30):
        n = int(rng.integers(20, 120))
        y = (rng.random(n) < 0.5).astype(int)
        y[:2] = [0, 1]
        s = rng.normal(size=n) + 1.5 * y
        if trial % 3 == 0:  # ties, including across classes
            s = np.round(s, 1)
        r = float(rng.choice([0.8, 0.9, 0.95]))
        out = high_recall_metrics(y, s, r)
        d, e = brute_force(y, s, r)
        assert abs(out["tnr_at_recall"] - d) < 1e-12, (trial, out, d)
        assert abs(out["pauc_recall"] - e) < 2e-3, (trial, out, e)
        m = int(np.floor(round((1 - r) * (y == 1).sum(), 9)))
        assert (s[y == 1] <= out["recall_threshold"]).sum() <= m
        # Positive rescaling (post-hoc temperature) changes tau only.
        scaled = high_recall_metrics(y, 2.5 * s, r)
        for key in ("tnr_at_recall", "pauc_recall", "tpr_at_threshold"):
            assert scaled[key] == out[key], (trial, key)
        assert np.isclose(scaled["recall_threshold"], 2.5 * out["recall_threshold"])
    print("30 random cases (10 with ties) match the brute-force definitions; invariant to scaling  OK")

    k = order_statistic_index(8455, 0.99, 0.05)
    scan = max(j for j in range(1, 200) if beta.ppf(0.95, j, 8455 + 1 - j) <= 0.01)
    assert k == scan == 70, (k, scan)
    print(f"order statistic for n_pos=8455, r=0.99, delta=0.05: k={k}  OK")

    # Coverage: the frozen tau keeps true recall >= r in at least ~95% of repetitions.
    n_pos, reps, hits = 2000, 2000, 0
    from scipy.stats import norm
    for _ in range(reps):
        pos = rng.normal(size=n_pos)
        y = np.r_[np.ones(n_pos, int), np.zeros(10, int)]
        tau = frozen_threshold(y, np.r_[pos, rng.normal(size=10) - 3], 0.99, 0.05)["tau"]
        hits += norm.sf(tau) >= 0.99  # true recall of N(0, 1) positives at tau
    print(f"coverage of recall >= 0.99 over {reps} repetitions: {hits / reps:.3f} (target >= 0.95)")
    assert hits / reps >= 0.94


def check_search(search_dir):
    from src.debbirth.data.load import load_prepared_splits
    from src.debbirth.evaluate.metrics import BinaryMetrics
    from src.debbirth.evaluate.operating_point import operating_point_report
    from src.debbirth.utils.paths import resolve_repo_path

    search_dir = resolve_repo_path(search_dir)
    search = json.loads((search_dir / "search.json").read_text(encoding="utf-8"))
    best = json.loads((search_dir / "best.json").read_text(encoding="utf-8"))
    run_dir = resolve_repo_path(best["run_dir"])
    family = search["family"]
    assert best["objective"]["metric"] == "pauc_recall", best["objective"]
    if family == "gp":
        from src.debbirth.models.gp.train import load_gp_run as load
    else:
        from src.debbirth.models.nn.train import load_trained_nn as load
    loaded = load(run_dir)
    cfg = loaded["train_cfg"]
    splits, _ = load_prepared_splits(cfg.data_dir, cfg.data_spec, cfg.data_splits)
    val = splits["val"]
    saved = json.loads((run_dir / "metrics" / "operating_point.json").read_text(encoding="utf-8"))
    metrics = BinaryMetrics.load_json(run_dir / "metrics" / "val_metrics.json") if family == "gp" else None
    details = loaded["predictor"].predict_prepared(val)
    recomputed = operating_point_report(val, details["logit"], recall_target=cfg.recall_target,
                                        delta=cfg.threshold_delta)
    assert recomputed == saved, "reloaded predictions give a different operating point"
    frozen = saved["frozen_threshold"]
    print(f"{family} {search['formulation']}: best trial {best['trial_id']} "
          f"pAUC={saved['selection_threshold']['pauc_recall']:.4f} "
          f"D={saved['selection_threshold']['tnr_at_recall']:.4f}; frozen tau={frozen['tau']:.4g} "
          f"(k={frozen['k']}, val TPR={frozen['val_tpr']:.4f}, TNR={frozen['val_tnr']:.4f}); "
          f"worst cell recall={saved['regional_recall_at_frozen_threshold']['worst_cell_recall']:.4f}")
    if metrics is not None:
        assert metrics.pauc_recall == saved["selection_threshold"]["pauc_recall"]
    print("  reload reproduces the saved operating point  OK")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--search-dir", action="append", default=[])
    args = parser.parse_args(argv)
    check_definitions()
    for search_dir in args.search_dir:
        check_search(search_dir)


if __name__ == "__main__":
    main()
