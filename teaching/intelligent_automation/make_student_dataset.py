"""Build the ML-course dataset from the LHS birth dataset, expressed in primary DEB parameters.

The label `reached_birth` depends only on (g, k, v_Hb, f). With the DEBtool `parscomp_st`
definitions and L_m = z, the compound parameters are monomials in the primary ones:

    g    = E_G * v / (z * p_M)
    k    = k_J * E_G / p_M
    v_Hb = E_Hb / (E_G * z^3) * kap / (1 - kap)

In log space (with logit(kap) for kap) these are three linear constraints on
x = log(z, v, E_G, p_M, k_J, E_Hb). For every LHS row we draw a "donor" parameter set from the
AmP-seeded dataset, keep its kap and f is taken from the LHS row, and move x0 = log(donor) to the
nearest point (Euclidean distance in log space) that reproduces the LHS (g, k, v_Hb) exactly:

    x = x0 + A^T (A A^T)^{-1} (t - A x0)

where A is the 3 x 6 exponent matrix and t = (log g, log k, log v_Hb - logit(kap)). The
adjustment is spread over all six parameters, so each stays close to its AmP-like value and no
column is mechanically independent of the label. Because (g, k, v_Hb, f) are unchanged, the
recorded get_lb2 labels apply without new simulations. kap is kept from the donor: letting it
move pushes it to within ~1e-7 of 1.

Donors are drawn uniformly over species and then uniformly over that species' perturbed
parameter sets, independently of the LHS row.

Only primary parameters are written; compound parameters are left for students to derive.
Columns that define or leak the label (lb, tb, lb<f, k*vHb<c) and simulation diagnostics
(success, execution_time, error_type, error_message) are excluded from the student file. They
are kept, with the source row and the original (g, k, v_Hb), in a separate instructor key.

Run from the repository root:
    conda run -n debbirth python teaching/intelligent_automation/make_student_dataset.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
COURSE_DIR = Path(__file__).resolve().parent

DEFAULT_SOURCE = REPO_ROOT / "data/processed/deb_reach_birth.csv"
DEFAULT_DONORS = REPO_ROOT / "data/raw/deb_reach_birth_noise_1p000_kapnoise_20p0_seed_42.csv"
DEFAULT_OUT = COURSE_DIR / "data/deb_reach_birth.csv"

PRIMARY_COLS = ["z", "v", "kap", "E_G", "p_M", "E_Hb", "k_J", "f"]
DONOR_COLS = ["z", "v", "kap", "E_G", "p_M", "E_Hb", "k_J"]
KEY_DIAGNOSTIC_COLS = ["lb", "tb", "lb<f", "k*vHb<c", "success", "execution_time", "error_type"]

# Exponents of (z, v, E_G, p_M, k_J, E_Hb) in g, k and v_Hb * (1 - kap) / kap.
LOG_COLS = ["z", "v", "E_G", "p_M", "k_J", "E_Hb"]
EXPONENTS = np.array([
    [-1, 1, 1, -1, 0, 0],   # g
    [0, 0, 1, -1, 1, 0],    # k
    [-3, 0, -1, 0, 0, 1],   # v_Hb (1 - kap) / kap
], dtype=float)


def load_donors(path: Path, trim: float) -> pd.DataFrame:
    """Valid donor parameter sets, trimmed to central quantiles of each donor column.

    The AmP-seeded generator used multiplicative U(0, 2) noise and a Beta draw for kap, which
    occasionally produced degenerate values (e.g. kap ~ 1e-304, z ~ 1e-18). Trimming kap and the
    logarithms of the other parameters to [trim, 1 - trim] quantiles removes them.
    """
    donors = pd.read_csv(path, usecols=["generator_species", "point_id", *DONOR_COLS])
    values = donors[DONOR_COLS].to_numpy(dtype=float)
    valid = np.isfinite(values).all(axis=1) & (values > 0).all(axis=1) & (donors["kap"] < 1).to_numpy()
    donors = donors.loc[valid]
    if trim > 0:
        keep = np.ones(len(donors), dtype=bool)
        for col in DONOR_COLS:
            x = donors[col].to_numpy(dtype=float)
            x = x if col == "kap" else np.log(x)
            lo, hi = np.quantile(x, [trim, 1 - trim])
            keep &= (x >= lo) & (x <= hi)
        donors = donors.loc[keep]
    return donors.sort_values(["generator_species", "point_id"]).reset_index(drop=True)


def sample_donors(donors: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Uniform over species, then uniform over that species' parameter sets."""
    counts = donors.groupby("generator_species", sort=True).size().to_numpy()
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    species = rng.integers(len(counts), size=n)
    rows = starts[species] + rng.integers(0, counts[species])
    return donors.iloc[rows].reset_index(drop=True)


def compound(p: pd.DataFrame) -> pd.DataFrame:
    """DEBtool parscomp_st compound parameters from primary parameters."""
    p_Am = p["z"] * p["p_M"] / p["kap"]
    E_m = p_Am / p["v"]
    k_M = p["p_M"] / p["E_G"]
    g = p["E_G"] / (p["kap"] * E_m)
    k = p["k_J"] / k_M
    v_Hb = p["E_Hb"] / p_Am * g**2 * k_M**3 / ((1 - p["kap"]) * p["v"] ** 2)
    return pd.DataFrame({"E_m": E_m, "k_M": k_M, "p_Am": p_Am, "g": g, "k": k, "v_Hb": v_Hb})


def single_column_auc(x: np.ndarray, y: np.ndarray) -> float:
    """ROC AUC of ranking rows by one column (Mann-Whitney U), ties averaged."""
    ranks = pd.Series(x).rank(method="average").to_numpy()
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def build(source: pd.DataFrame, donors: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    d = sample_donors(donors, len(source), rng)
    kap = d["kap"].to_numpy(dtype=float)
    x0 = np.log(d[LOG_COLS].to_numpy(dtype=float))
    target = np.column_stack([
        np.log(source["g"].to_numpy(dtype=float)),
        np.log(source["k"].to_numpy(dtype=float)),
        np.log(source["v_Hb"].to_numpy(dtype=float)) - np.log(kap / (1 - kap)),
    ])
    A = EXPONENTS
    projector = A.T @ np.linalg.inv(A @ A.T)
    x = x0 + (target - x0 @ A.T) @ projector.T

    out = pd.DataFrame(np.exp(x), columns=LOG_COLS)
    out["kap"] = kap
    out["f"] = source["f"].to_numpy(dtype=float)
    out["generator_species"] = d["generator_species"].to_numpy()
    out["point_id"] = out.groupby("generator_species").cumcount() + 1
    out = out[["generator_species", "point_id", *PRIMARY_COLS]]

    values = out[PRIMARY_COLS].to_numpy()
    if not (np.isfinite(values).all() and (values > 0).all()):
        raise ValueError("Non-finite or nonpositive primary parameter produced.")
    back = compound(out)
    for col in ("g", "k", "v_Hb"):
        err = np.max(np.abs(back[col].to_numpy() / source[col].to_numpy(dtype=float) - 1))
        if err > 1e-9:
            raise ValueError(f"Round trip for {col} failed: max relative error {err:.3e}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--donors", type=Path, default=DEFAULT_DONORS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--donor-trim", type=float, default=0.01,
                        help="Quantile trimmed from each tail of each donor column (default 0.01).")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    source = pd.read_csv(args.source)
    donors = load_donors(args.donors, args.donor_trim)
    students = build(source, donors, rng)
    students["reached_birth"] = source["reached_birth"].astype(bool).to_numpy()

    key = pd.DataFrame({"student_row": np.arange(len(source)), "source_row": source.index.to_numpy()})
    key = pd.concat([key, source[["g", "k", "v_Hb", "f", "reached_birth", *KEY_DIAGNOSTIC_COLS]]], axis=1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    key_path = args.out.with_name(args.out.stem + "_instructor_key.csv")
    meta_path = args.out.with_name(args.out.stem + "_metadata.json")
    students.to_csv(args.out, index=False)
    key.to_csv(key_path, index=False)

    def rel(p: Path) -> str:
        p = p.resolve()
        return p.relative_to(REPO_ROOT).as_posix() if p.is_relative_to(REPO_ROOT) else str(p)

    y = students["reached_birth"].to_numpy()
    auc = {c: single_column_auc(students[c].to_numpy(), y) for c in PRIMARY_COLS}
    meta = {
        "source": rel(args.source), "donors": rel(args.donors), "seed": args.seed,
        "scheme": "minimum-change log-space projection of donor parameters (kap fixed)",
        "donor_trim": args.donor_trim, "donor_sets_available": len(donors),
        "rows": len(students),
        "donor_species_available": int(donors["generator_species"].nunique()),
        "donor_species_used": int(students["generator_species"].nunique()),
        "positive_fraction": float(y.mean()),
        "single_column_auc": auc,
        "columns": list(students.columns),
    }
    meta_path.write_text(json.dumps(meta, indent=2))

    print(json.dumps(meta, indent=2))
    print(students[PRIMARY_COLS].describe(percentiles=[0.01, 0.5, 0.99]).T.to_string())
    print(f"Wrote {args.out}\n      {key_path}\n      {meta_path}")


if __name__ == "__main__":
    main()
