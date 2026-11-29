# Labels against the analytical bounds (T14)

Completed 2026-11-28 in conda `debbirth`, with the T17 exit-flag check of feasible labels. This report covers:

- the region classification and label contradictions;
- the test of the conjectured bound $\Psi > k^{-3}$ for $k > 1$;
- the width of the undecided band;
- where solver failures sit relative to the boundary;
- training coverage near the boundary.

**Summary.**

- **Proven bounds.** No label contradicts them. The model-free rules decide 54% of rows.
- **Conjecture.** No valid get_lb2 solution contradicts it, but it stays unproven.
- **Failures labelled infeasible.** They depart from the mathematics in two corners, each with $\gamma < 0.1$:
  - $k > 7$: 1,326 failures inside the observed feasible region;
  - $k \le 1$: about 2,300–5,300 failures (estimated) are feasible according to a bracketed solve.
- **Elsewhere,** failures sit where the points are infeasible anyway.
- **Coverage.** Every $(\gamma, k)$ cell has training rows near the practical boundary.

Labels are evidence about the get_lb2 practical target; they cannot prove the conjecture. It stays "Not established" in `docs/birth_equations.md`.

**Update (2026-11-29).** The bound has since been proven for every $\gamma$ and $k > 1$ (Theorem 3 in `docs/birth_equations.md`, partly computer-assisted). Region B below is therefore proven feasible, and its 343 infeasible labels are wrong by proof. The rest of this report is unchanged and describes the state on 2026-11-28.

## Reproduce

```powershell
conda run -n debbirth python experiments/audit_analytical_bounds.py
```

The [script](../experiments/audit_analytical_bounds.py) reads the three processed splits and never modifies them. It writes to `results/runs/analytical_bounds_audit/`, which Git ignores. Snapshots of its small outputs are in [analytical_bounds_audit/](analytical_bounds_audit/):

- [summary.json](analytical_bounds_audit/summary.json): headline counts, source hashes, versions and code revision.
- Cross-tabulations: [region_by_diagnostic.csv](analytical_bounds_audit/region_by_diagnostic.csv), [region_by_diagnostic_k_regime.csv](analytical_bounds_audit/region_by_diagnostic_k_regime.csv), [region_by_split.csv](analytical_bounds_audit/region_by_split.csv).
- The length-bracket check: [p6_consistency.csv](analytical_bounds_audit/p6_consistency.csv).
- Per-cell statistics for $k > 1$: [conjecture_band_position.csv](analytical_bounds_audit/conjecture_band_position.csv).
- The 343 flagged rows: [flagged_rows.csv](analytical_bounds_audit/flagged_rows.csv).
- Failure neighbourhoods: [failure_neighbourhood_counts.csv](analytical_bounds_audit/failure_neighbourhood_counts.csv). The full per-row file stays in the run directory.
- Boundary coverage per cell: [boundary_coverage.csv](analytical_bounds_audit/boundary_coverage.csv).
- Bracketed decisions for a sample of $k \le 1$ failures: [band_failure_decisions.csv](analytical_bounds_audit/band_failure_decisions.csv). These come from [sample_band_failures.py](../experiments/sample_band_failures.py) followed by [bracketed_birth_check.m](../experiments/bracketed_birth_check.m).

## Definitions

The coordinates are $\gamma = g/f$, $\nu_b = v_H^b/f^3$ and $x_b = \gamma/(1+\gamma)$, all computed in the log domain. For $k > 1$, $\lambda_{\mathrm{low}} = x_b/(k-1+x_b)$.

| Region | Condition | Status |
| --- | --- | --- |
| A, proven feasible | $\nu_b < 1$ ($k \le 1$), or $\nu_b < \lambda_{\mathrm{low}}^3$ ($k > 1$) | proven, (P14) |
| B, conjectured feasible | $k > 1$ and $\lambda_{\mathrm{low}}^3 \le \nu_b < k^{-3}$ | feasible only if the conjecture holds |
| C, band | other rows with $k\nu_b < 1$ | undetermined by the bounds |
| D, proven infeasible | $k\nu_b \ge 1$ | proven, Corollary 3 |

All inequalities are strict as written. Exact ties have probability zero under LHS sampling, so no tolerance is applied.

For $k > 1$, the band position is

$$
t = \frac{\log(k^3\nu_b)}{2\log k} .
$$

$t = 0$ is the conjectured bound $k^{-3}$ and $t = 1$ is the proven upper bound $1/k$, so the conjecture says $\Psi$ corresponds to $t > 0$ for every $\gamma$.

**Solver diagnostics.** The generator calls get_lb2 and labels a row feasible when the returned length satisfies both birth conditions.

| Diagnostic | Definition |
| --- | --- |
| `solved_valid` | `success = true`, and $\lambda_b = l_b/f$ is consistent with (P6), or $\lambda_b \ge 1$ |
| `solved_degenerate` | `success = true`, but $\lambda_b$ is at or below the lower edge of the (P6) bracket |
| `nonconvergence` | `success = false` without a timeout (get_lb2 returned `info = 0`) |
| `timeout` | `error_type = time_limit_reached` (the six-second budget) |

The consistency check comes from (P6). Solving $\nu_b = \Phi(\lambda_b)$ for $\lambda_b \le 1$ requires

- $\nu_b^{1/3} < \lambda_b < (k\nu_b)^{1/3}$ for $k > 1$;
- $(k\nu_b)^{1/3} < \lambda_b < \nu_b^{1/3}$ for $k < 1$.

## A third failure mode: degenerate roots

Of the 134,062 rows where get_lb2 reported success:

- **Inside the (P6) bracket:** 92,228 rows with $\lambda_b < 1$. Every one of them satisfies the bracket.
- **Growth-limited:** 40,254 rows with $\lambda_b \ge 1$, all labelled infeasible.
- **Degenerate:** 1,580 rows (412 with $k \le 1$, 1,168 with $k > 1$) with $l_b$ between $2.4\times10^{-16}$ and $6.9\times10^{-15}$. These are below the bracket by many orders of magnitude.

Nothing lies between the bracket and the degenerate values.

A degenerate length is not a solution of the birth equation. It fails the maturity condition trivially and so produces an infeasible label. These rows are `success = true` with `error_type = none`, so T02 counted them among the 49,518 "successful rows labeled infeasible".

Under the practical policy, they are solver failures like nonconvergence, and their negative labels are kept. Analyses that need get_lb2 solutions should use `solved_valid`, not `success`.

## get_lb2 recheck in MATLAB

This section asks whether the failures below $k^{-3}$ are genuine infeasibility or failures of get_lb2's root search. It is a diagnostic only: no labels were changed.

**Rows.** [select_get_lb2_recheck.py](../experiments/select_get_lb2_recheck.py) picks 22 rows ([rows](analytical_bounds_audit/get_lb2_recheck_rows.csv)):

- 16 failures, all from region B in the corner $k > 7$, $\gamma < 0.1$: 8 degenerate roots and 8 nonconvergence rows;
- 4 valid feasible controls from the same corner;
- 2 valid feasible controls with $k < 6$.

**Run.** [get_lb2_recheck.m](../experiments/get_lb2_recheck.m) solves each row four ways ([results](analytical_bounds_audit/get_lb2_recheck.csv)). The environment was MATLAB R2025a with the local DEBtool_M checkout `dab109ba` (2025-10-29); `get_lb2.m` there is unmodified. The versions used to generate the dataset are not recorded.

| Method | What it does |
| --- | --- |
| `orig` | DEBtool `get_lb2([g k v_Hb], f)`, as the generator calls it |
| `dflt` | a copy of the same algorithm that also reports fzero's exit flag and residual |
| `tight` | the copy with `odeset('RelTol',1e-8,'AbsTol',1e-12)` |
| `brkt` | the copy with default ODE options, with fzero bracketed by the (P6) interval $f\nu_b^{1/3} < l_b < f(k\nu_b)^{1/3}$ |

### Findings

1. **The generator accepts fzero's failure flags as success.** `get_lb2` returns fzero's exit flag as `info`. In every degenerate case the flag was −5, "may have converged to a singular point", with a residual of about $10^{37}$ to $10^{40}$.
   - The generator's `if ~info` check treats −5 as success. `get_lb2` itself rejects only `lb < 0`, `lb > 1` and NaN.
   - So a degenerate root is fzero stopping at the pole of the residual at $l_b = 0$. Because the residual contains the term $-x_b g v_H^b / l_b^3$, it changes sign across that pole.
2. **Degenerate roots and nonconvergence are the same failure.** Whether the stopping point lands at $+10^{-16}$ (accepted, and labelled through the birth conditions) or $-10^{-16}$ (rejected as `info = 0`) is effectively a coin flip.
   - 4 of the 16 failures switched category on rerun: two degenerate rows became nonconvergence, and two nonconvergence rows became degenerate.
   - Two nonconvergence rows instead converged to a spurious negative root, $l_b \approx -0.003$, with exit flag 1.
3. **ODE tolerance is not the cause.** Tighter tolerances fixed none of the 16 failures. They also broke 3 of the 4 corner controls, which landed on the pole.
4. **A root exists inside the (P6) bracket for every failure.** With the bracketed search, all 16 rows converge with exit flag 1 and residuals of $10^{-13}$ or smaller. The root lies inside the (P6) bracket and satisfies both of the generator's birth conditions, so the label would be feasible. For all 6 controls, the bracketed search reproduces the original $l_b$ to about $10^{-10}$ relative.

### What this shows

- **The sampled failures are not infeasibility.** They are failures of get_lb2's unbracketed root search, which starts from $l_b = (v_H^b)^{1/3}$ and crosses the pole at $l_b = 0$.
- **The conjecture.** Every one of the 16 sampled region B rows is feasible by a converged solution, which agrees with it. The remaining 327 failures in region B were not rechecked.
- **Limitations.**
  - This is numerical evidence for individual points, not a proof.
  - The dataset was generated with unrecorded MATLAB and DEBtool versions, so exact reproduction cannot be checked.
  - Why the failures switch on sharply at $k \approx 7$ is not explained. A plausible cause is where fzero's outward search from its starting point first finds a sign change, but this was not checked.
- **Labels.** They remain unchanged under the practical policy. Relabelling or excluding these rows is a policy decision; it is not made here.

## Regions and contradictions

| Region | Rows | Feasible | Infeasible | Infeasible by diagnostic |
| --- | ---: | ---: | ---: | --- |
| A, proven feasible | 50,334 | 50,334 | 0 | — |
| B, conjectured feasible ($k > 1$) | 7,805 | 7,462 | 343 | 175 nonconvergence, 168 degenerate, 0 valid, 0 timeout |
| C, band | 83,823 | 26,748 | 57,075 | all diagnostics |
| D, proven infeasible | 58,027 | 0 | 58,027 | all diagnostics |

- **No feasible label in D.** There is no schema or label error against the necessary condition. T02 found the same.
- **No infeasible label in A.** For all $k$, get_lb2 never failed below the proven lower bound in the sampled data. For $k \le 1$, though, the generator samples only one decade below $\nu_b = 1$.
- **Model-free resolution.** The proven rules settle 54.2% of rows. Adding the conjectured rule would raise that to 58.1%.
- **Timeouts.** All 606 occur at $k < 1$: 299 in the band and 307 in D. None is relevant to the conjecture.
- **By split, region B infeasible rows** number 271 (train), 36 (validation) and 36 (test).

## Test of the conjecture ($k > 1$, 39,999 rows)

![Band position of k > 1 rows](analytical_bounds_audit/conjecture_margin.png)

**No counterexample.** None of the 14,920 infeasible rows with a valid get_lb2 solution lies below $k^{-3}$. No feasible row lies above $1/k$, consistent with the proven upper bound. Each valid infeasible row gives an upper bound on $\Psi$, and each feasible row a lower bound. The table brackets $\Psi$ in each $(\gamma, k)$ cell between the highest feasible $t$ (left of the slash) and the lowest valid-infeasible $t$ (right):

| $k$ \ $\log_{10}\gamma$ | (-3, -2] | (-2, -1] | (-1, 0] | (0, 1] | (1, 2] | (2, 3] |
| --- | --- | --- | --- | --- | --- | --- |
| (1, 1.5] | 0.97 / 1.00 | 0.98 / 0.92 | 0.79 / 0.40 | 0.20 / 0.11 | 0.067 / 0.040 | 0.015 / 0.046 |
| (1.5, 2] | 0.98 / 1.00 | 0.97 / 0.94 | 0.84 / 0.47 | 0.21 / 0.14 | 0.066 / 0.029 | 0.005 / 0.032 |
| (2, 3] | 1.00 / 1.00 | 0.98 / 0.92 | 0.88 / 0.38 | 0.27 / 0.078 | 0.055 / 0.025 | 0.012 / 0.031 |
| (3, 5] | 1.00 / 0.99 | 0.98 / 0.93 | 0.88 / 0.38 | 0.23 / 0.073 | 0.047 / 0.030 | 0.008 / 0.010 |
| (5, 7] | 0.99 / 0.99 | 0.98 / 0.96 | 0.88 / 0.28 | 0.22 / 0.057 | 0.035 / 0.024 | -0.010 / 0.018 |
| (7, 10] | 0.19 / — | 0.98 / 0.99 | 0.87 / 0.31 | 0.18 / 0.067 | 0.039 / 0.020 | -0.009 / 0.034 |

Within a cell, the feasible and infeasible ranges overlap because $\Psi$ varies across the cell's $\gamma$ and $k$.

**The data follow the proven limits.** At small $\gamma$, the boundary sits near $t = 1$ ($\Psi \to 1/k$). As $\gamma$ grows, it falls steadily towards $t = 0$ ($\Psi \to k^{-3}$, Corollary 4).

The decisive region is large $\gamma$. There the boundary is within a few hundredths of the band of $k^{-3}$:

- In the $\log_{10}\gamma \in (2, 3]$ cells with $k > 5$, feasible rows reach $t \approx -0.01$, while valid infeasible rows start at $t = 0.018$ to $0.034$.
- At this sampling density the labels therefore bracket $k^{-3}$ itself. They cannot tell whether $\Psi$ approaches its limit from above, which is the substance of the conjecture.
- A test in this regime would need targeted sampling at large $\gamma$ near $t = 0$ (T11), or an analytical argument.

**Uninformative corner.** All 343 infeasible labels in region B come from solver failures:

- **Location:** $k > 5.4$ and $\gamma < 0.1$. All but one have $k > 7$.
- **What the solver does there:** with $k > 7$, get_lb2 fails throughout the band, from $t \approx -0.57$ (the bottom of the sampled range) to above $t = 1$. In the $\gamma \in (10^{-2}, 10^{-1})$ cell, the failures are interleaved with feasible rows up to $t = 0.98$.
- **Interpretation:** the failure pattern is not ordered by maturity, so it reflects get_lb2 instability rather than a critical surface. The neighbouring well-solved cells place $\Psi$ near $1/k$ there, far above $k^{-3}$.
- **Consequence:** the labels in this corner give no evidence on the conjecture either way.

![Region B outcomes over (gamma, k)](analytical_bounds_audit/region_B_gamma_k.png)

**Evidence range.** These conclusions cover

- $\gamma \in [10^{-3}, 10^{3}]$, $k \in (1, 10]$ and $f \in [0.1, 1]$;
- excluding the corner $k > 5.4$, $\gamma < 0.1$;
- with the large-$\gamma$ resolution limit above.

## Consequences

- **T15, lower bound for $k > 1$.**
  - The proven $L = 3\log\lambda_{\mathrm{low}}$ conflicts with no label in the data, practical failures included.
  - $L = -3\log k$ is consistent with every valid get_lb2 solution. It would, however, force feasible predictions on the 343 region B rows that the practical policy labels infeasible. That is 0.17% of all rows and 4.4% of region B, concentrated in the high-$k$, small-$\gamma$ corner.
  - Recommendation: keep the proven bound as the default. Treat $-3\log k$ as an ablation, and report its effect on regional recall in that corner.
- **Boundary formulations in the corner.** The practical labels at $k > 7$, $\gamma < 0.1$ are not monotone in $\nu_b$. Any boundary model, which is monotone in $\nu_b$ by construction, will misclassify part of this corner. The full-parameter and normalized formulations have no such constraint. Expect this to show up in the T08E regional recall diagnostics.
- **Label policy.** No change. Degenerate roots join timeouts and nonconvergence as practical failures with negative labels. Use `solved_valid` rather than `success` when solver solutions matter. A degenerate root is not a valid solution, and labels from it say nothing about the mathematics.
- **Generator.** Fixed in T17 (see below): it now requires `info > 0` and the (P6) bracket on $l_b$. A bracketed search, which would avoid the pole entirely, is part of T16. Any regeneration must record the solver policy and versions.
- **Sampling (T11).** The generator's $k > 1$ lower edge $f^3/k^3$, widened by one decade, brackets the observed boundary in every cell. At large $\gamma$, where the boundary sits next to that edge, the extra decade supplies the feasible side. No change is needed for model training. Testing the conjecture directly would need dense sampling around $t = 0$ at large $\gamma$, and a solver that does not fail in the corner.

## Exit flags of the feasible labels (T17)

Completed 2026-11-28. The generator accepted any nonzero get_lb2 `info`, which is fzero's exit flag. A failed fzero run that stopped inside $(0, f)$ and happened to satisfy both birth conditions would therefore have produced a false feasible label. The (P6) bracket alone cannot rule this out.

**Run.**

1. [check_feasible_exitflags.m](../experiments/check_feasible_exitflags.m) reran the get_lb2 algorithm on all 84,544 feasible-labelled split rows. It used [get_lb2_diag.m](../experiments/get_lb2_diag.m) with default ODE options and the generator's six-second budget, in MATLAB R2025a with DEBtool_M `dab109ba`.
2. [analyze_feasible_exitflags.py](../experiments/analyze_feasible_exitflags.py) summarized the rerun ([summary](analytical_bounds_audit/t17_summary.json)).
3. [verify_stored_lb.m](../experiments/verify_stored_lb.m) checked the stored lengths of the rows that did not reproduce ([rows](analytical_bounds_audit/t17_not_reproduced.csv), [verification](analytical_bounds_audit/t17_verify_stored_lb.csv)).

**Results.**

| Outcome | Rows |
| --- | ---: |
| Reproduced: exit flag 1, feasible, inside (P6), $l_b$ within $10^{-6}$ relative (max $3.6\times10^{-8}$) | 84,491 |
| Not reproduced in today's environment: 4 with flag −3, 7 with flag −5, 39 converging to a spurious root with $l_b > 1$ (rejected as `info = 0`), 3 timeouts | 53 |

For all 53 non-reproduced rows, the stored $l_b$ is a genuine root of get_lb2's shooting equation:

- the residual at the stored value is $10^{-14}$ to $10^{-11}$;
- it changes sign within $\pm10^{-4}$ relative;
- fzero bracketed there returns the stored value to $1.4\times10^{-9}$.

Their labels therefore come from valid solutions.

**Conclusion.** No feasible label in the dataset comes from a failed fzero run, so nothing needs relabelling. The exit-flag bug affected only infeasible labels, which are negative under the practical policy anyway.

**Reproducibility.** The 53 rows sit at small $k$ ($1.1\times10^{-4}$ to $0.036$) and small $g$ (0.001 to 0.026). Most have $v_H^b > 1$, so fzero starts at $l_b = (v_H^b)^{1/3} > 1$. The original run solved them; today's MATLAB and DEBtool do not.

Regenerating the data in today's environment, even with the fixed generator, would label these points infeasible. 3,720 similar rows did reproduce, so this is not a deterministic rule. The practical target therefore depends on the environment in this corner. The dataset's original versions were not recorded.

**A bracketed search removes this dependence.** For all 53 rows, fzero bracketed by the (P6) interval, $\min(\nu_b^{1/3}, (k\nu_b)^{1/3}) < \lambda_b < \min(1, \max(\nu_b^{1/3}, (k\nu_b)^{1/3}))$ with default ODE options, recovers the stored $l_b$ to $10^{-9}$ relative, with exit flag 1, in about 0.01 s per row. This was a scratch check, not a committed script. The bracketed search is the basis of T16.

## Width of the undecided band

![Band width](analytical_bounds_audit/band_width.png)

The proven bounds leave $\nu_b$ undecided between $L$ and $U = 1/k$. Here $L = 1$ for $k \le 1$, and $L = \lambda_{\mathrm{low}}^3$ for $k > 1$. The width $\log_{10}(U/L)$ follows from the bounds alone:

- **$k \le 1$:** the width is $-\log_{10}k$ decades, independent of $\gamma$. That is 1 decade at $k = 0.1$ and 4 at $k = 10^{-4}$.
- **$k > 1$:** the width is $-\log_{10}k - 3\log_{10}\lambda_{\mathrm{low}}$.
  - It is small at large $\gamma$: 0.6 decades at $k = 2$ and 2.0 at $k = 10$, with $\gamma = 10^3$.
  - It explodes at small $\gamma$, where $\lambda_{\mathrm{low}} \approx \gamma/(k-1)$: 8.7 decades at $k = 2$ and 10.9 at $k = 10$, with $\gamma = 10^{-3}$.
  - There the boundary sits near $1/k$, at the top of the band (Figure above, $t \approx 1$). So the proven lower bound is very loose.
- **$k = 1$:** the width is zero, since $\Psi = 1$.

**For T15.** Write $W = U - L$ and $p = \sigma(G)$, so $F = L + W p$, and $p$ is the boundary's relative position in the band. A model must reach $G = \operatorname{logit}(p)$, and $\partial F/\partial G = W p(1-p)$ scales every gradient that reaches $G$. Estimates use the observed boundary from the $k > 1$ table (midpoint of the highest feasible and lowest valid-infeasible $t$):

| $\gamma$ | $k$ | $W$ (decades) | $p$ | $G$ | $\partial F/\partial G$ (nats) | mid-band slope $W/4$ / actual | $G$ with $L = -3\log k$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.003 | 1.25 | 5.6 | 0.9993 | 7.3 | 0.009 | 360× | 3.9 |
| 0.003 | 8.5 | 9.2 | 0.998 | 6.2 | 0.043 | 120× | 4.6 |
| 3.2 | 1.25 | 0.27 | 0.40 | −0.4 | 0.15 | 1× | −1.7 |
| 3.2 | 8.5 | 2.2 | 0.25 | −1.1 | 0.94 | 1.3× | −2.0 |
| 316 | 1.25 | 0.19 | 0.034 | −3.3 | 0.015 | 8× | −3.5 |
| 316 | 8.5 | 1.9 | 0.014 | −4.3 | 0.059 | 18× | −4.4 |

- **Both bounds are tight at opposite ends of $\gamma$.** The boundary sits at the top of the band at small $\gamma$ (observed $\Psi \approx 1/k$) and at the bottom at large $\gamma$, where $\lambda_{\mathrm{low}}^3 \to k^{-3} \leftarrow \Psi$ (Corollary 4). The same holds for $k < 1$ as $\gamma \to \infty$, where $\Psi \to 1 = L$. So $G \to \pm\infty$ at the $\gamma$ extremes, whatever squashing function replaces $\sigma$. Within the sampled range, $G$ must span roughly −4 to +7.
- **The magnitude is not the problem; the gradient scale is.** At small $\gamma$, a unit of $G$ moves $F$ by 0.01–0.04 nats, 100–360 times less than mid-band. At large $\gamma$ it is 8–18 times less. Precision is not at risk, since an error of 1 in $G$ is a small error in $F$. Learning, however, is: shared network weights, or a GP's fitness, receive almost no signal from these regions once they are roughly right. Expect the $\gamma$ extremes to converge last and to need more epochs or generations, and expect weak selection pressure there for GP.
- **$k \to 1$.** $W \to 0$ pins $F$ to $\log\Psi = 0$ regardless of $G$, as intended.
- **The conjectured $L = -3\log k$** reduces the small-$\gamma$ demand ($G$ of 4–4.6 instead of 6–7, and a narrower band). It does nothing at large $\gamma$, it is unproven, and it conflicts with the practical labels in the $k > 7$ corner.
- **Mitigations to compare in T15:**
  - more training steps or a learning-rate schedule;
  - a fixed gain $F = L + W\sigma(aG)$, which shrinks the required range of $G$ but leaves the relative slopes unchanged;
  - reporting the reached range of $G$ and regional recall at both $\gamma$ extremes against the unconstrained boundary model.

## Where solver failures sit

Every row that get_lb2 failed on (nonconvergence, degenerate root, timeout) is labelled infeasible. For each failure, the audit takes its 10 nearest rows with a valid solution, in $(\log_{10}\gamma, \log_{10}k, \log_{10}\nu_b)$ measured in decades. It then groups the failure by the share of those neighbours labelled feasible:

- **feasible region:** at least 0.8;
- **near the boundary:** between 0.2 and 0.8;
- **infeasible region:** at most 0.2.

| Regime | Infeasible region | Near the boundary | Feasible region |
| --- | ---: | ---: | ---: |
| $k \le 1$ | 58,304 | 1,851 | 1,022 |
| $k > 1$ | 4,876 | 128 | 1,326 |

The 20 failures in region D with feasible neighbours are an artifact of the neighbourhood at the $1/k$ edge; region D is proven infeasible.

![Failures for k ≤ 1 and boundary coverage](analytical_bounds_audit/failures_and_coverage.png)

**$k > 1$.** The 1,326 feasible-region failures lie at $k > 5.4$ (almost all above 7) and $\gamma < 1$. This is the corner analysed above. The bracketed search recovered a feasible root for all 16 sampled points there.

**$k \le 1$, $\gamma \ge 0.1$: failures are correct infeasible outcomes.**

- The 20,523 band failures here are nearly all in the infeasible region.
- A bracketed solve ([bracketed_birth_check.m](../experiments/bracketed_birth_check.m)) found no birth length with $\lambda_b \le 1$ for any of the 41 sampled points. They are growth-limited and infeasible: for $k \le 1$, $\Phi$ increases on $(0, 1]$ (Lemma 5), so no root up to 1 means $\nu_b > \Phi(1) = \Psi$.
- Among infeasible band rows with $k \le 1$, the share reported as nonconvergence rises with $f$: 23% for $f \in (0.1, 0.3]$, 48%, 64%, 81%, then 94% for $f > 0.9$. Valid infeasible solutions have $l_b < 1$ throughout.
- This fits get_lb2 rejecting any $l_b > 1$ (`info = 0`) when the growth-limited solution has $\lambda_b > 1/f$. It is inferred, not observed directly: those rows store no $l_b$.

**$k \le 1$, $\gamma < 0.1$: many failures are feasible.** On the infeasible side of the band, almost no valid get_lb2 solution exists here, and failures and timeouts dominate. A bracketed solve on 25 sampled failures per neighbourhood group gave:

| Neighbourhood ($k \le 1$, $\gamma < 0.1$) | Failures | Feasible in sample | Estimated feasible (95% interval) |
| --- | ---: | ---: | ---: |
| Feasible region | 1,022 | 25 / 25 | 880–1,022 |
| Near the boundary | 1,745 | 16 / 25 | 750–1,430 |
| Infeasible region | 5,773 | 7 / 25 | 700–2,800 |

- **Size.** About 2,300 to 5,300 rows, or 1–3% of the data (central estimate 3,800), are labelled infeasible but are feasible by a converged bracketed solve.
- **Where.** They lie at $\gamma < 0.1$ and $k$ from $10^{-4}$ to $0.1$, mostly below $\gamma = 10^{-1.5}$.
- **Effect.** Here the practical boundary sits well below $\Psi$, and the neighbourhood method understates the gap: the neighbours themselves are biased towards the solvable side.
- **Not a timeout policy effect.** These are not mainly timeouts (299 timeouts in total, all at $\gamma < 0.02$). They are root-search failures like those in the $k > 7$ corner. T17 found the same small-$k$, small-$g$ corner among the feasible labels the current environment no longer reproduces.

## Two numerical failure modes from the equations

For every $(\gamma, k)$ the feasible set is the interval $(0, \Psi)$ (Theorems 1 and 2, both directions proved). So feasibility can only switch once as $\nu_b$ grows. The non-monotone labels in both corners cannot be mathematical; they are numerical.

`docs/birth_equations.md` predicts two places where get_lb2's shooting residual is singular. get_lb2's unbracketed fzero, which starts at $\lambda_0 = \nu_b^{1/3}$, finds both:

1. **The pole at $\lambda_b = 0$.** The residual contains $-x_b g v_H^b / l_b^3$. This produces the degenerate roots (exit flag −5 at $l_b \approx 10^{-15}$) that dominate the $k > 7$ corner.
2. **The finite-egg limit $\lambda_{\max}(\gamma)$.** By Lemma 1, eggs exist only for $\lambda_b < \lambda_{\max} = [(1+\gamma)^{1/3} I_\infty]^{-1}$. At $\lambda_{\max}$ the initial reserve becomes infinite and the trajectory of Eq. (18) breaks down.
   - The limit is about 4.0 for $\gamma \le 0.01$, 4.2 at $\gamma = 0.1$, 5.5 at $\gamma = 1$, 15 at $\gamma = 10$ and 72 at $\gamma = 100$.
   - For every band point with $k \le 1$, the start $\lambda_0 = \nu_b^{1/3}$ exceeds 1, so the search begins outside the region the theory covers.
   - I traced fzero (a scratch check) on 33 sampled $k \le 1$, $\gamma < 0.1$ failures from the feasible and near-boundary groups. In 31 of them, the search ended at the singularity: it walked from $\lambda_0 \approx 2.5$–$4$ to $\lambda \approx 4.0$–$4.5$, or stayed beyond $\lambda_{\max}$ when it started there (up to $\lambda_0 = 13$). There it stopped with flag −5, returned NaN (flag −3), or reported convergence (flag 1) at a spurious root. In the other 2, today's environment found the genuine root below 1.
   - **This explains why the $k \le 1$ corner sits at small $\gamma$.** Only there is $\lambda_{\max}$ close enough to the start for the search to reach it.
   - Starting beyond $\lambda_{\max}$ predicts failure on its own: 9,586 of 10,150 such band rows with $k \le 1$ fail (94%).

**Spurious "growth-limited" solutions.** Because fzero can report convergence at the singularity, some rows recorded as solved are not solutions. 1,412 solved rows (all $k \le 1$: $k \le 0.16$, $0.004 < \gamma < 3.7$) have $\lambda_b$ at or beyond $\lambda_{\max}$, where no egg exists: 845 in the band and 567 in region D.

- In region D the infeasible label is still correct.
- In the band, these rows are undecided, not verified infeasible. A length above 1 that was not checked against (P6) does not prove that no birth length up to 1 exists.
- The T17 generator fix checks (P6) only for $\lambda_b < 1$, so it still accepts these.

**Both failure modes lie outside the (P6) bracket.** The bracket stays inside $(0, 1) \subset (0, \lambda_{\max})$, since $\lambda_{\max} > 1$ (P1). So a bracketed solver avoids both singularities by construction. It decides infeasibility as "no sign change on the bracket", not by trusting a root above 1.

## Coverage near the boundary

The coverage check uses training rows. A row counts as near the practical boundary when its 10 nearest training rows contain both labels.

- All 120 half-decade cells over $\log_{10}\gamma \in [-3, 3]$ and $\log_{10}k \in [-4, 1]$ contain such rows: 12,483 in total, with no empty cell.
- The 8 cells with fewer than 20 sit in the top $\gamma$ column, $\log_{10}\gamma \in (2.5, 3]$, for $k \le 1$. That is the sampling edge: $\gamma$ reaches $10^3$ only when $g$ is near 100 and $f$ near 0.1. These cells hold about 150 training rows each, against about 1,600 elsewhere. T02's sparse bins are at the same $\gamma$ extremes.
- The small-$\gamma$ corners are well covered by rows. Their limitation is the label quality just described, not sample count.

No additional sampling is needed for coverage of the practical target. If $\gamma$ near $10^3$ matters for applications, a targeted top-up there is cheap (T11).

## Consequences of the failure analysis

- **Label policy (decision for the user).** Under the practical policy, solver failures stay negative. The two corners are:
  - **$k > 7$, $\gamma < 0.1$:** at least 343 rows below $k^{-3}$, and 1,326 failures inside the observed feasible region;
  - **$k \le 1$, $\gamma < 0.1$:** an estimated 2,300–5,300 rows.

  Together they put several thousand mathematically feasible points into the negative class, concentrated in two corners. For a deployment where falsely rejecting a feasible point is costly, a model trained on these labels will learn to reject there. Three options:

  1. Keep the labels and report regional recall for both corners (T08E diagnostics).
  2. Relabel failures in the band with the bracketed solver. That is about 9,900 band failures in the two corners, at about 0.01 s each.
  3. Regenerate the labels with a robust solver (T16).

  Options 2 and 3 change the target from "get_lb2 succeeds" to mathematical feasibility, and must be recorded as a policy change.
- **Boundary formulations.** In both corners the practical labels are not monotone in $\nu_b$. A boundary model cannot represent that and will put its boundary somewhere inside the failure region.
- **T11 and T16.** A bracketed solver removes both corners and the dependence on the MATLAB/DEBtool version found in T17.
