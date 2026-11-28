"""Select a small set of k > 1 rows for the get_lb2 recheck (T14).

Run from the repository root in conda debbirth:
    python experiments/select_get_lb2_recheck.py
Writes results/runs/get_lb2_recheck/rows.csv for experiments/get_lb2_recheck.m.

Rows come from the high-k, small-gamma corner (k > 7, gamma < 0.1) at band
position t < 0.9, where neighbouring well-solved cells place the boundary near
t ~ 0.98, so the rows are expected to be feasible:
  8 degenerate roots and 8 nonconvergence rows (all below k^-3, i.e. in region B),
  4 valid feasible rows from the same corner, 2 valid rows from k < 6 (controls).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from audit_analytical_bounds import ROOT, add_bounds, add_diagnostics, load_splits

SEED = 0


def main():
    df = add_diagnostics(add_bounds(load_splits(ROOT / "data/processed")))
    df["t"] = np.where(df.k > 1, df.conj_margin / (2 * np.log(df.k)), np.nan)
    corner = df[(df.k > 7) & (df.log_gamma < np.log(0.1)) & (df.t < 0.9)]
    picks = [
        corner[(corner.diagnostic == "solved_degenerate") & (corner.t < 0)].sample(8, random_state=SEED),
        corner[(corner.diagnostic == "nonconvergence") & (corner.t < 0)].sample(8, random_state=SEED),
        corner[(corner.diagnostic == "solved_valid") & corner.reached_birth].sample(4, random_state=SEED),
        df[(df.k > 1) & (df.k < 6) & (df.log_gamma < np.log(0.1)) & (df.diagnostic == "solved_valid")
           & df.reached_birth].sample(2, random_state=SEED),
    ]
    rows = (np.concatenate([p.index for p in picks]))
    out = df.loc[rows, ["split", "g", "k", "v_Hb", "f", "lb", "reached_birth", "success", "diagnostic", "t"]]
    out.insert(0, "row", rows)
    outdir = ROOT / "results/runs/get_lb2_recheck"
    outdir.mkdir(parents=True, exist_ok=True)
    # %.17g keeps every double exactly for MATLAB.
    out.to_csv(outdir / "rows.csv", index=False, float_format="%.17g")
    print(out.to_string())


if __name__ == "__main__":
    main()
