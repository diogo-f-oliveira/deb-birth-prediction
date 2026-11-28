"""Read-only T14 audit of the split labels against the analytical bounds on Psi.

Run from the repository root in conda debbirth:
    python experiments/audit_analytical_bounds.py [--outdir DIR]

Classifies every split row by its position relative to the proven band of
docs/birth_equations.md (P14)-(P15) and the conjectured k > 1 bound Psi > k^-3,
and cross-tabulates labels by solver diagnostic. It never changes labels or
input CSVs; outputs go to results/runs/analytical_bounds_audit/ by default.

Regions (strict inequalities; ties have probability zero under LHS sampling):
  A_proven_feasible  nu_b < 1 (k <= 1), or nu_b < lambda_low^3 (k > 1)
  B_conjectured      k > 1 and lambda_low^3 <= nu_b < k^-3 (feasible only if the conjecture holds)
  C_band             remaining rows with k * nu_b < 1
  D_infeasible       k * nu_b >= 1

Diagnostics:
  solved_valid       get_lb2 succeeded and lambda_b = lb/f satisfies the (P6) bracket
                     on Phi, or lambda_b >= 1 (growth-limited; P6 is stated for lambda_b <= 1)
  solved_degenerate  get_lb2 succeeded but lambda_b <= the P6 lower edge
                     (in practice lb ~ 1e-15): not a solution of nu_b = Phi(lambda_b)
  nonconvergence     success = false without a recorded timeout (get_lb2 info = 0)
  timeout            error_type = time_limit_reached (six-second budget)
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")
REGIONS = ("A_proven_feasible", "B_conjectured", "C_band", "D_infeasible")
DIAGNOSTICS = ("solved_valid", "solved_degenerate", "nonconvergence", "timeout")


def load_splits(data_dir: Path) -> pd.DataFrame:
    frames = []
    for split in SPLITS:
        df = pd.read_csv(data_dir / f"{split}.csv", float_precision="round_trip")
        for col in ("reached_birth", "success"):
            mapped = df[col].astype(str).str.lower().map({"true": True, "false": False})
            if mapped.isna().any():
                raise ValueError(f"Unexpected boolean in {split}.csv column {col}")
            df[col] = mapped.astype(bool)
        frames.append(df.assign(split=split))
    df = pd.concat(frames, ignore_index=True)
    x = df[["g", "k", "v_Hb", "f"]].to_numpy(float)
    if not (np.isfinite(x).all() and (x > 0).all()):
        raise ValueError("Split inputs must be finite and positive.")
    return df


def add_bounds(df: pd.DataFrame) -> pd.DataFrame:
    """Normalized coordinates and log-domain bounds; lambda_low only for k > 1."""
    out = df.copy()
    log_k = np.log(out.k)
    out["log_gamma"] = np.log(out.g) - np.log(out.f)
    out["log_nu_b"] = np.log(out.v_Hb) - 3 * np.log(out.f)
    out["x_b"] = 1.0 / (1.0 + np.exp(-out.log_gamma))
    kgt1 = out.k > 1
    log_lambda_low = np.full(len(out), np.nan)
    log_lambda_low[kgt1] = np.log(out.x_b[kgt1]) - np.log(out.k[kgt1] - 1 + out.x_b[kgt1])
    out["log_lower"] = np.where(kgt1, 3 * log_lambda_low, 0.0)   # proven lower bound on log Psi
    out["log_upper"] = -log_k                                    # proven upper bound on log Psi
    out["log_conj"] = np.where(kgt1, -3 * log_k, np.nan)         # conjectured lower bound
    out["conj_margin"] = out.log_nu_b + 3 * log_k                # log(k^3 nu_b); < 0 below k^-3
    out["region"] = np.select(
        [out.log_nu_b + log_k >= 0, out.log_nu_b < out.log_lower,
         kgt1 & (out.conj_margin < 0)],
        ["D_infeasible", "A_proven_feasible", "B_conjectured"], "C_band")
    return out


def add_diagnostics(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    lam = out.lb / out.f
    nu = np.exp(out.log_nu_b)
    # (P6): lambda^3/k < Phi < lambda^3 (k > 1); lambda^3 < Phi < lambda^3/k (k < 1).
    # Solving nu = Phi(lambda) for lambda <= 1 brackets lambda between these cube roots.
    p6_low = np.cbrt(np.where(out.k > 1, nu, out.k * nu))
    out["lambda_b"] = lam
    out["p6_low"] = p6_low
    timeout = out.error_type.eq("time_limit_reached")
    out["diagnostic"] = np.select(
        [timeout, ~out.success, out.success & (lam <= p6_low) & (lam < 1)],
        ["timeout", "nonconvergence", "solved_degenerate"], "solved_valid")
    return out


def crosstab(df, rows):
    table = (df.groupby([*rows, "reached_birth"]).size().unstack("reached_birth", fill_value=0)
             .rename(columns={False: "infeasible", True: "feasible"}))
    for col in ("infeasible", "feasible"):
        if col not in table:
            table[col] = 0
    table["rows"] = table.infeasible + table.feasible
    return table[["rows", "feasible", "infeasible"]]


def p6_consistency(df):
    """Solved rows with lambda_b < 1: where does lambda_b fall relative to the P6 bracket?"""
    s = df[df.success & (df.lambda_b < 1)]
    nu = np.exp(s.log_nu_b)
    hi = np.cbrt(np.where(s.k > 1, s.k * nu, nu))
    status = np.select([s.lambda_b <= s.p6_low, s.lambda_b >= hi], ["below", "above"], "inside")
    return (pd.Series(status, index=s.index).groupby([s.k > 1, s.reached_birth, status]).size()
            .rename_axis(["k_gt_1", "reached_birth", "p6_bracket"]).rename("rows"))


def conjecture_evidence(df):
    """Closest approach of valid infeasible solutions to k^-3, and of feasible rows above it."""
    k1 = df[df.k > 1]
    valid_inf = k1[(k1.diagnostic == "solved_valid") & ~k1.reached_birth]
    feas = k1[k1.reached_birth]
    deg = k1[k1.diagnostic == "solved_degenerate"]
    nonconv_b = k1[(k1.region == "B_conjectured") & (k1.diagnostic == "nonconvergence")]

    def row_summary(row):
        return {c: float(row[c]) for c in ("g", "k", "v_Hb", "f", "lambda_b", "conj_margin", "log_gamma")}

    closest = valid_inf.loc[valid_inf.conj_margin.idxmin()]
    by_lambda = valid_inf.assign(growth_limited=valid_inf.lambda_b >= 1).groupby("growth_limited").conj_margin.min()
    return {
        "k_gt_1_rows": len(k1),
        "valid_infeasible_below_k_minus_3": int((valid_inf.conj_margin < 0).sum()),
        "min_conj_margin_valid_infeasible": float(closest.conj_margin),
        "min_conj_margin_valid_infeasible_by_growth_limited": {str(k): float(v) for k, v in by_lambda.items()},
        "closest_valid_infeasible_row": row_summary(closest),
        "max_conj_margin_feasible": float(feas.conj_margin.max()),
        "feasible_rows_below_k_minus_3": int((feas.conj_margin < 0).sum()),
        "degenerate_rows_k_gt_1": len(deg),
        "degenerate_region_counts": deg.region.value_counts().to_dict(),
        "degenerate_k_range": [float(deg.k.min()), float(deg.k.max())] if len(deg) else None,
        "degenerate_log10_gamma_range": ([float(deg.log_gamma.min() / np.log(10)),
                                          float(deg.log_gamma.max() / np.log(10))] if len(deg) else None),
        "region_B_nonconvergence_rows": len(nonconv_b),
        "region_B_nonconvergence_k_range": ([float(nonconv_b.k.min()), float(nonconv_b.k.max())]
                                            if len(nonconv_b) else None),
        "region_B_nonconvergence_log10_gamma_range": (
            [float(nonconv_b.log_gamma.min() / np.log(10)), float(nonconv_b.log_gamma.max() / np.log(10))]
            if len(nonconv_b) else None),
        "evidence_range": {
            "log10_gamma": [float(k1.log_gamma.min() / np.log(10)), float(k1.log_gamma.max() / np.log(10))],
            "k": [float(k1.k.min()), float(k1.k.max())], "f": [float(k1.f.min()), float(k1.f.max())],
        },
    }


GAMMA_EDGES = (-3, -2, -1, 0, 1, 2, 3)   # log10(gamma)
K_EDGES = (1, 1.5, 2, 3, 5, 7, 10)


def band_position_table(df):
    """Per (log10 gamma, k) cell for k > 1, statistics of the band position
    t = log(k^3 nu_b) / (2 log k): t = 0 at the conjectured bound k^-3, t = 1 at the
    proven upper bound 1/k. Psi lies between max t (feasible) and min t (valid infeasible)."""
    k1 = df[df.k > 1].copy()
    k1["t"] = k1.conj_margin / (2 * np.log(k1.k))
    k1["log10_gamma_bin"] = pd.cut(k1.log_gamma / np.log(10), GAMMA_EDGES)
    k1["k_bin"] = pd.cut(k1.k, K_EDGES)
    keys = ["k_bin", "log10_gamma_bin"]
    valid_inf = k1[(k1.diagnostic == "solved_valid") & ~k1.reached_birth]
    failed = k1[~k1.reached_birth & k1.diagnostic.isin(["solved_degenerate", "nonconvergence", "timeout"])]
    g = lambda x: x.groupby(keys, observed=False)
    return pd.DataFrame({
        "rows": g(k1).size(),
        "min_t_sampled": g(k1).t.min(),
        "max_t_feasible": g(k1[k1.reached_birth]).t.max(),
        "min_t_valid_infeasible": g(valid_inf).t.min(),
        "valid_infeasible_rows": g(valid_inf).size(),
        "min_t_failed": g(failed).t.min(),
        "failed_rows_below_k_minus_3": g(failed[failed.t < 0]).size(),
    })


STYLE = {  # category -> (label, color, marker size)
    "feasible": ("feasible", "#1f77b4", 2),
    "solved_valid": ("infeasible, valid get_lb2 solution", "#d62728", 2),
    "solved_degenerate": ("infeasible, degenerate root (lb ~ 0)", "#ff7f0e", 6),
    "nonconvergence": ("infeasible, nonconvergence", "#7f7f7f", 4),
    "timeout": ("infeasible, timeout", "#000000", 8),
}


def categories(df):
    return np.where(df.reached_birth, "feasible", df.diagnostic)


def write_plots(df, outdir):
    k1 = df[df.k > 1]
    cat = categories(k1)
    log10_gamma = k1.log_gamma / np.log(10)

    t = k1.conj_margin / (2 * np.log(k1.k))
    panels = (("all k > 1", k1.k > 1), ("k > 7", k1.k > 7))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True, constrained_layout=True)
    for ax, (title, sel) in zip(axes, panels):
        for key in ("feasible", "solved_valid", "nonconvergence", "solved_degenerate", "timeout"):
            m = (cat == key) & sel
            label, color, size = STYLE[key]
            ax.scatter(log10_gamma[m], t[m], s=size, c=color, lw=0,
                       alpha=0.5 if key in ("feasible", "solved_valid") else 0.9,
                       label=f"{label} ({m.sum()})", rasterized=True)
        ax.axhline(0, color="green", lw=1.5, label=r"conjectured bound $\nu_b = k^{-3}$ (t = 0)")
        ax.axhline(1, color="k", lw=1, ls="--", label=r"proven upper bound $\nu_b = 1/k$ (t = 1)")
        ax.set_ylim(-1.6, 1.6)
        ax.set_xlabel(r"$\log_{10}\gamma$")
        ax.set_title(title)
        ax.legend(fontsize=7, markerscale=2, loc="lower left")
    axes[0].set_ylabel(r"band position $t = \log(k^3\nu_b) / (2\log k)$")
    fig.suptitle(r"k > 1: outcomes relative to the conjectured bound $k^{-3}$ and the upper bound $1/k$")
    fig.savefig(outdir / "conjecture_margin.png", dpi=170)
    plt.close(fig)

    b = k1[k1.region == "B_conjectured"]
    cb = categories(b)
    fig, ax = plt.subplots(figsize=(7, 4.6), constrained_layout=True)
    for key in ("feasible", "nonconvergence", "solved_degenerate", "solved_valid", "timeout"):
        m = cb == key
        if not m.any():
            continue
        label, color, size = STYLE[key]
        ax.scatter(b.log_gamma[m] / np.log(10), np.log10(b.k[m]), s=max(size, 3), c=color, lw=0,
                   alpha=0.6 if key == "feasible" else 0.9, label=f"{label} ({m.sum()})", rasterized=True)
    ax.set_xlabel(r"$\log_{10}\gamma$")
    ax.set_ylabel(r"$\log_{10}k$")
    ax.set_title(r"Region B ($\lambda_{low}^3 \leq \nu_b < k^{-3}$): outcomes over $(\gamma, k)$")
    ax.legend(fontsize=7, markerscale=2)
    fig.savefig(outdir / "region_B_gamma_k.png", dpi=170)
    plt.close(fig)
    return ["conjecture_margin.png", "region_B_gamma_k.png"]


def git_revision():
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True)
        return {"commit": rev.stdout.strip(), "dirty": bool(dirty.stdout.strip())}
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--outdir", type=Path, default=ROOT / "results/runs/analytical_bounds_audit")
    args = parser.parse_args()
    outdir = args.outdir.resolve()
    if outdir.is_relative_to((ROOT / "data").resolve()):
        raise ValueError("Refusing to write audit outputs under data/.")

    df = add_diagnostics(add_bounds(load_splits(args.data_dir)))
    outdir.mkdir(parents=True, exist_ok=True)

    region_diag = crosstab(df, ["region", "diagnostic"])
    region_diag_k = crosstab(df.assign(k_gt_1=df.k > 1), ["k_gt_1", "region", "diagnostic"])
    region_split = crosstab(df, ["split", "region"])
    region_diag.to_csv(outdir / "region_by_diagnostic.csv")
    region_diag_k.to_csv(outdir / "region_by_diagnostic_k_regime.csv")
    region_split.to_csv(outdir / "region_by_split.csv")
    p6 = p6_consistency(df)
    p6.to_csv(outdir / "p6_consistency.csv")
    bins = band_position_table(df)
    bins.to_csv(outdir / "conjecture_band_position.csv")
    flagged = df[(df.region.isin(["A_proven_feasible", "B_conjectured"]) & ~df.reached_birth)
                 | ((df.region == "D_infeasible") & df.reached_birth)]
    flagged[["split", "g", "k", "v_Hb", "f", "lb", "lambda_b", "reached_birth", "success", "error_type",
             "execution_time", "region", "diagnostic", "log_gamma", "log_nu_b", "conj_margin"]
            ].to_csv(outdir / "flagged_rows.csv", index=False)

    resolved = df.region.isin(["A_proven_feasible", "D_infeasible"])
    summary = {
        "task": "T14 (conjecture test and region classification)",
        "rows": len(df),
        "model_free_resolved_fraction": float(resolved.mean()),
        "model_free_resolved_fraction_with_conjecture": float((resolved | (df.region == "B_conjectured")).mean()),
        "region_counts": df.region.value_counts().to_dict(),
        "contradictions": {
            "feasible_in_D": int(((df.region == "D_infeasible") & df.reached_birth).sum()),
            "infeasible_in_A": int(((df.region == "A_proven_feasible") & ~df.reached_birth).sum()),
            "infeasible_in_B_by_diagnostic": df[(df.region == "B_conjectured") & ~df.reached_birth]
            .diagnostic.value_counts().to_dict(),
        },
        "degenerate_rows_all_k": int((df.diagnostic == "solved_degenerate").sum()),
        "degenerate_max_lambda_b": float(df.loc[df.diagnostic == "solved_degenerate", "lambda_b"].max()),
        "conjecture": conjecture_evidence(df),
        "figures": write_plots(df, outdir),
        "python": platform.python_version(),
        "versions": {p: importlib.metadata.version(p) for p in ("numpy", "pandas", "matplotlib")},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "git": git_revision(),
        "source_files": {s: {"path": str((args.data_dir / f"{s}.csv").resolve().relative_to(ROOT)),
                             "sha256": hashlib.sha256((args.data_dir / f"{s}.csv").read_bytes()).hexdigest()}
                         for s in SPLITS},
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    pd.set_option("display.width", 200)
    print(region_diag_k.to_string(), "\n")
    print(p6.to_string(), "\n")
    for col in ("max_t_feasible", "min_t_valid_infeasible", "failed_rows_below_k_minus_3"):
        print(col, "\n", bins[col].unstack("log10_gamma_bin").round(3).to_string(), "\n")
    print(json.dumps({k: summary[k] for k in ("model_free_resolved_fraction",
                      "model_free_resolved_fraction_with_conjecture", "contradictions", "conjecture")}, indent=2))
    print(f"Audit outputs: {outdir}")


if __name__ == "__main__":
    main()
