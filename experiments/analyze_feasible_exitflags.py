"""Summarize the T17 rerun of get_lb2 on feasible labels.

Run from the repository root in conda debbirth, after
experiments/check_feasible_exitflags.m:
    python experiments/analyze_feasible_exitflags.py
Reads results/runs/t17_feasible_exitflags/exitflags.csv and writes, in the same
directory, summary.json and not_reproduced.csv (rows whose rerun did not give
exit flag 1, a feasible label inside the (P6) bracket and lb within 1e-6 of the
stored value). not_reproduced.csv is the input of experiments/verify_stored_lb.m.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/runs/t17_feasible_exitflags"
REL_TOL = 1e-6


def main():
    d = pd.read_csv(RUN / "exitflags.csv")
    if d.row.duplicated().any():
        raise ValueError("Duplicate rows in exitflags.csv")
    reproduced = ((d.status == "ok") & (d.exitflag == 1) & (d.label == 1) & (d.p6_ok == 1)
                  & (d.rel_diff_lb <= REL_TOL))
    bad = d[~reproduced]
    bad.to_csv(RUN / "not_reproduced.csv", index=False, float_format="%.17g")
    summary = {
        "rows": len(d),
        "reproduced_exitflag_1": int(reproduced.sum()),
        "not_reproduced": len(bad),
        "status": d.status.value_counts().to_dict(),
        "exitflag_counts": {str(k): int(v) for k, v in d.exitflag.value_counts(dropna=False).items()},
        "not_reproduced_by_split": bad.split.value_counts().to_dict(),
        "not_reproduced_ranges": {c: [float(bad[c].min()), float(bad[c].max())] for c in ("g", "k", "v_Hb", "f")},
        "max_rel_diff_lb_reproduced": float(d.loc[reproduced, "rel_diff_lb"].max()),
        "rel_tol": REL_TOL,
    }
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
