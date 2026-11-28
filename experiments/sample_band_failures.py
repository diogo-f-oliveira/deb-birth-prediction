"""Sample k <= 1 band failures for the bracketed feasibility check (T14).

Run from the repository root in conda debbirth, after
experiments/audit_analytical_bounds.py:
    python experiments/sample_band_failures.py
Reads results/runs/analytical_bounds_audit/failure_neighbourhoods.csv and writes
results/runs/band_failure_check/rows.csv: up to 25 failed rows (seed 0) per
neighbourhood group (feasible region, near boundary, infeasible region, from
the 10 nearest valid solutions) and per gamma range (gamma < 0.1 or >= 0.1),
all with k <= 1 inside the proven band. Input of experiments/bracketed_birth_check.m.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from audit_analytical_bounds import ROOT

PER_GROUP = 25
SEED = 0


def main():
    f = pd.read_csv(ROOT / "results/runs/analytical_bounds_audit/failure_neighbourhoods.csv")
    f = f[(f.k <= 1) & (f.region == "C_band")].copy()
    f["gamma_range"] = np.where(f.log_gamma < np.log(0.1), "gamma<0.1", "gamma>=0.1")
    f["group"] = f.neighbourhood + "|" + f.gamma_range
    sizes = f.group.value_counts()
    out = pd.concat([g.sample(min(PER_GROUP, len(g)), random_state=SEED) for _, g in f.groupby("group")])
    out = out.merge(sizes.rename("group_size"), left_on="group", right_index=True)
    outdir = ROOT / "results/runs/band_failure_check"
    outdir.mkdir(parents=True, exist_ok=True)
    out.to_csv(outdir / "rows.csv", index=False, float_format="%.17g")
    print(out.groupby("group").agg(sampled=("g", "size"), group_size=("group_size", "first")))


if __name__ == "__main__":
    main()
