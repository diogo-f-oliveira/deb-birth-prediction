"""Finite verification step of Proposition 7 in docs/birth_equations.md.

Proposition 7 reduces Psi > k^-3 (all k > 1) on [GAMMA_MIN, 32] to the inequality

    A(gamma) > 1 - x_b^(3/2),   A(gamma) = int_0^inf q(t)^(4/3) e^(-t) dt,
    q(t) = (1 + gamma) / (exp(gamma t) + gamma),   x_b = gamma / (1 + gamma).

Both sides decrease in gamma (shown in the proof). So on each cell [g_i, g_{i+1}] of a
grid it suffices that A(g_{i+1}) > 1 - x_b(g_i)^(3/2). The integrand decreases in t, so the
right-endpoint Riemann sum over [0, T] is a guaranteed lower bound on A. Floating-point
error in these sums is below 1e-10. The script requires a margin of at least 1e-6 in every
cell. gamma >= 32 is covered analytically by Proposition 5.

Run from the repository root:
    conda run -n debbirth python -m experiments.checks.psi_k3_bound
"""
import numpy as np

GAMMA_MIN = 2.75
GAMMA_MAX = 32.0
CELL_RATIO = 1.002     # g_{i+1} / g_i
STEP = 2e-5            # Riemann step h in t
T_MAX = 40.0
MIN_MARGIN = 1e-6

T = np.arange(1, int(T_MAX / STEP) + 1) * STEP   # right endpoints


def a_lower(gamma: float) -> float:
    """Right-endpoint Riemann sum of the decreasing integrand: a lower bound on A(gamma)."""
    gt = gamma * T
    # Terms with gamma*t >= 700 are dropped (set to 0), which keeps the sum a lower bound.
    q = np.where(gt < 700.0, (1.0 + gamma) / (np.exp(np.minimum(gt, 700.0)) + gamma), 0.0)
    return float(STEP * np.sum(q ** (4.0 / 3.0) * np.exp(-T)))


def rhs(gamma: float) -> float:
    xb = gamma / (1.0 + gamma)
    return 1.0 - xb ** 1.5


def main() -> None:
    n = int(np.ceil(np.log(GAMMA_MAX / GAMMA_MIN) / np.log(CELL_RATIO)))
    grid = GAMMA_MIN * CELL_RATIO ** np.arange(n + 1)
    grid[-1] = max(grid[-1], GAMMA_MAX)
    a_vals = np.array([a_lower(g) for g in grid])
    margins = a_vals[1:] - np.array([rhs(g) for g in grid[:-1]])
    worst = int(np.argmin(margins))
    print(f"cells: {n} on [{GAMMA_MIN}, {grid[-1]:.4f}]")
    print(f"worst margin {margins[worst]:.3e} on [{grid[worst]:.5f}, {grid[worst + 1]:.5f}]")
    if not (margins > MIN_MARGIN).all():
        raise SystemExit("FAILED: some cell has margin <= MIN_MARGIN")
    print("PASSED: A(gamma) > 1 - x_b^(3/2) on every cell")


if __name__ == "__main__":
    main()
