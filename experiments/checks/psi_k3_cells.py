"""Finite verification step of Proposition 8 in docs/birth_equations.md.

Proposition 8 covers the region left open by Propositions 6-7 and Lemma 9:
0.05 <= gamma <= 2.75, with lambda = lambda_k in [lambda_plus(gamma), 1) when gamma < 2/3
and in (0, 1) otherwise.

In the coordinates (gamma, lambda) with lambda = lambda_k, Lemma 7 says Psi > k^-3 iff
1 - j > Delta, where
    rho = x_b + (1 - x_b) lambda,   k lambda = rho^(-1/2),
    Delta = 1 - x_b sqrt(rho) / (1 + lambda (1 - x_b) / (1 + sqrt(rho)))       (P26)
    1 - j = int_1^inf w dF,   w = (lambda(eps)/lambda_b)^3,   F = 1 - exp(-k sigma),
    lambda(eps)/lambda_b = q^(1/3) / (1 - c I(eps)),  q = (1+gamma)/(eps+gamma),
    c = lambda_b (1+gamma)^(1/3),   k sigma(eps) = (k lambda_b / gamma) int_1^eps (lambda/lambda_b) dr/r.
Over a cell [g0, g1] x [l0, l1], every factor is monotone in gamma and lambda, so the
script builds a lower bound on 1 - j and an upper bound on Delta for the whole cell. Each
bound errs in a known direction:
  * I(eps; g1) by right Riemann sums (decreasing integrand), so c I >= l0 (1+g0)^(1/3) I_lo;
  * w_lo = running minimum of q(eps; g0) / (1 - cI_lo)^3, which is <= w and decreasing;
  * k sigma by lower Riemann sums with rho(g1, l1)^(-1/2) / g1;
  * 1 - j >= sum_i m_i [F_lo(e_i) - F_lo(e_{i-1})], by Abel summation (see the doc);
  * Delta <= 1 - x_b(g0) sqrt(rho(g0, l0)) / (1 + l1 (1 - x_b(g0)) / (1 + sqrt(rho(g0, l0)))).
Cells that fail are bisected, up to MAX_DEPTH times. Cells that Proposition 6 already
covers (g1 < 2/3 and l1 <= lambda_plus(g1)) are skipped.

Run from the repository root:
    conda run -n debbirth python -m experiments.checks.psi_k3_cells
"""
import numpy as np

G_MIN, G_MAX = 0.05, 2.75
MAX_DEPTH = 10
TOL = 1e-9
N_EPS = 3000
S = np.concatenate([[0.0], np.geomspace(1e-8, 1e8, N_EPS)])   # eps - 1
E = 1.0 + S
DE = np.diff(E)                                               # interval widths


def lam_plus(g):
    return ((3 - 5 * g) + np.sqrt(max(9 - 6 * g - 11 * g * g, 0.0))) / 6


def cell_passes(g0, g1, l0, l1):
    xb0 = g0 / (1 + g0)
    xb1 = g1 / (1 + g1)
    # Upper bound on Delta over the cell (P26).
    sr0 = np.sqrt(xb0 + (1 - xb0) * l0)
    delta_up = 1 - xb0 * sr0 / (1 + l1 * (1 - xb0) / (1 + sr0))
    # Lower bound on I(eps; gamma) for every gamma <= g1: right Riemann sums.
    phi = 1.0 / (3 * E[1:] * (E[1:] + g1) ** (4 / 3))
    i_lo = np.concatenate([[0.0], np.cumsum(phi * DE)])
    ci_lo = l0 * (1 + g0) ** (1 / 3) * i_lo
    q0 = (1 + g0) / (E + g0)
    # Lower bound on k sigma: integrand q^(1/3)/r (right end) times 1/(1 - cI) (left end).
    klam = (xb1 + (1 - xb1) * l1) ** -0.5
    integrand = q0[1:] ** (1 / 3) / E[1:] / (1 - ci_lo[:-1])
    ksig_lo = (klam / g1) * np.concatenate([[0.0], np.cumsum(integrand * DE)])
    f_lo = -np.expm1(-ksig_lo)
    # Decreasing lower bound on w, then the Abel-summation lower bound on 1 - j.
    m = np.minimum.accumulate(q0 / (1 - ci_lo) ** 3)
    one_minus_j_lo = float(np.sum(m[1:] * np.diff(f_lo)))
    return one_minus_j_lo - delta_up > TOL, one_minus_j_lo - delta_up


def covered_by_prop6(g1, l1):
    return g1 < 2 / 3 and l1 <= lam_plus(g1) - 1e-12


def main():
    g_edges = np.geomspace(G_MIN, G_MAX, 61)
    l_edges = np.linspace(0.0, 1.0, 41)
    stack = [(g_edges[i], g_edges[i + 1], l_edges[j], l_edges[j + 1], 0)
             for i in range(len(g_edges) - 1) for j in range(len(l_edges) - 1)]
    passed = skipped = 0
    worst = np.inf
    failures = []
    while stack:
        g0, g1, l0, l1, d = stack.pop()
        if covered_by_prop6(g1, l1):
            skipped += 1
            continue
        ok, margin = cell_passes(g0, g1, l0, l1)
        if ok:
            passed += 1
            worst = min(worst, margin)
        elif d < MAX_DEPTH:
            gm, lm = np.sqrt(g0 * g1), 0.5 * (l0 + l1)
            stack += [(g0, gm, l0, lm, d + 1), (gm, g1, l0, lm, d + 1),
                      (g0, gm, lm, l1, d + 1), (gm, g1, lm, l1, d + 1)]
        else:
            failures.append((g0, g1, l0, l1, margin))
    print(f"cells passed: {passed}, skipped (Proposition 6): {skipped}, failed: {len(failures)}")
    print(f"worst margin among passed cells: {worst:.3e}")
    if failures:
        for f in failures[:20]:
            print("FAILED cell gamma [%.5f, %.5f] lambda [%.6f, %.6f] margin %.3e" % f)
        raise SystemExit("FAILED")
    print("PASSED: 1 - j > Delta on every cell")


if __name__ == "__main__":
    main()
