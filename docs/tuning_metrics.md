# Tuning metrics for application-driven model selection

Status: implemented (T08E, 2026-11-28). The tuner's default objective is now `pauc_recall` (E); see "Implementation" at the end.

## Goal

The surrogate will be used in two places:

1. inside DEB parameter calibration;
2. as a differentiable feasibility loss when training neural networks.

Comparability with the CONTROLO'26 paper is not a selection criterion. Two requirements follow from these applications.

- **The error costs are asymmetric.** A *false rejection* (a feasible set predicted infeasible) silently removes feasible parameter space and can bias a calibration. A *false acceptance* costs at most a wasted `get_lb2` call, which then reports the set as infeasible. False rejections must therefore be rare: recall on the feasible class is a constraint, not one term in a balanced average.
- **The model must be reliable everywhere in the domain.** Calibration moves through subspaces far from the AmP species, so the target distribution is the LHS domain itself, not the AmP population. Metrics must not depend on class prevalence. Regional reliability is checked separately (see "Regional reliability" below).

`f1_macro` fails the first requirement: it weighs both errors equally at a fixed 0.5 threshold. Precision fails the second, because it depends on prevalence. Expected cost with a very large false-rejection cost c_FN reduces to a high-recall constraint, so it adds a hard-to-choose cost ratio without changing the outcome.

## Notation

- The positive class is feasible (`reached_birth = 1`).
- `s` is the model's classification logit. For the boundary model, `s = (F - log nu_b)/T`.
- A sample is predicted feasible when `s > tau` (strict).
- On validation there are `n_pos` feasible and `n_neg` infeasible samples.
- Recall: `TPR = TP / (TP + FN)`. Specificity: `TNR = TN / (TN + FP) = 1 - FPR`.

## Metric D: specificity at a fixed recall

```
D_r = TNR(tau_r),   tau_r = the highest threshold with TPR >= r
```

Computing `tau_r`:

1. Sort the validation positives' scores in ascending order: `s_(1) <= ... <= s_(n_pos)`.
2. Allow `m = floor((1 - r) * n_pos)` false negatives.
3. Set `tau_r = s_(m)`. Under the strict rule, the `m` lowest-scoring positives are rejected.
4. `D_r = #{negatives with s <= tau_r} / n_neg`.

**Example** (current validation split: `n_pos = 8455`, `n_neg = 11544`, `r = 0.99`):

- `m = 84` and `tau = s_(84)`, so `TPR = 8371/8455 = 0.99006`.
- If 11,200 negatives score at or below `tau`, then `D = 0.970`, and 344 infeasible sets are falsely accepted.

D is the operating point you would deploy: what fraction of infeasible sets is still caught when 99% of feasible sets must pass.

## Metric E: partial AUROC over the high-recall band

```
E_r = 1/(1 - r) * integral_r^1 TNR(tau(t)) dt
```

Here `tau(t)` is the threshold that gives recall `t`. In words, E_r is the average specificity over all recall levels from `r` to 1.

**Exact form on validation data.** Let `TNR_i` be the specificity at the order-statistic threshold that allows `i` misses (`TNR_m = D`). The ROC curve is a step function, so the integral is exact:

```
E_r = [ (TNR_0 + ... + TNR_{m-1}) / n_pos + ((1 - r) - m/n_pos) * TNR_m ] / (1 - r)
```

Up to the last partial step, E_r is the mean, over the `m` lowest-scoring feasible points, of the specificity at the threshold just below each one. It approximates the probability that a random infeasible sample scores below a random feasible sample drawn from the hardest `(1 - r)` fraction of feasible samples.

**Use the band [r, 1].** Each of the `m` hardest positives carries weight `1/m`, so no single point dominates the average. The labels are deterministic `get_lb2` outcomes, so there is no reason to truncate the band. E uses all `m` boundary-adjacent positives rather than one quantile, so it varies less between trials than D. D and E agree when the ROC curve is flat in the band.

**Implementation note.** sklearn's `roc_auc_score(max_fpr=...)` truncates FPR, not TPR, and applies McClish standardization. Compute E directly from the sorted scores.

## Why D and E suit the goals

- **They constrain the expensive error explicitly**, through the recall target `r`.
- **They do not depend on prevalence**, since TPR and TNR are conditional on the true class. The LHS class balance comes from the sampling ranges and has no application meaning.
- **They are rank-based.** Monotone transforms of the score, including a post-training temperature, leave them unchanged. Hyperparameter selection is therefore separate from temperature fitting (T08). A temperature fixed *during* training changes the learned F and remains a hyperparameter they can select.
- **The threshold has a physical meaning for the boundary model.** `s > tau` is equivalent to `F - log nu_b > T * tau`, a uniform safety margin in log maturity. That margin is the offset to use in a feasibility loss. Report it separately from the canonical `margin > 0` decision.

## Setting the threshold

**During tuning.** Compute `tau_r` inside each trial's metric, on the full validation set. It is deterministic, not a searched hyperparameter.

Fitting `tau` on the data that scores it is slightly optimistic: realized recall on new data scatters around `r` with standard deviation `sqrt(r(1 - r)/n_pos)`. Here that is about 0.0011, or roughly ±9 false negatives. Every trial shares this bias, so the ranking of trials is barely affected.

Splitting validation into a threshold half and a scoring half would remove the bias but double the objective's noise. Noise is what lets the search reward lucky trials, so do not halve.

**For the frozen deployment threshold, raise `r` using an order-statistic bound.** For exchangeable continuous scores, choosing `tau = s_(k)` gives a miss rate on new feasible samples, `P(s_new <= tau)`, distributed as `Beta(k, n_pos + 1 - k)`. Choose the largest `k` such that:

```
BetaInv(1 - delta; k, n_pos + 1 - k) <= 1 - r
```

With `n_pos = 8455`, `r = 0.99` and `delta = 0.05`:

- `k = 70`, an effective `r` of about 0.9917, gives 95% confidence that recall is at least 0.99.
- The naive `k = 84` only bounds the miss rate at 1.18% with 95% confidence.

Save `tau`, `k`, `r` and `delta` with the selected run. The test split then reports TPR and TNR at the frozen `tau`, with no re-selection on test.

**Scope of the guarantee.** It holds for the LHS sampling distribution. A calibration path samples the domain differently, which is why regional checks are also needed.

## Regional reliability

Global D and E are averages over the LHS domain. A model can reach 0.99 recall overall and still fail in one region. To check regions:

- **Choose cells in `(log gamma, k)`, not `nu_b`.** The boundary is a surface over `(gamma, k)`, and `nu_b` runs across it. Each cell is a patch of the boundary.
- **Report each cell's recall at the global `tau`, and the worst cell, for every trial.** It is cheap.
- **Make it a constraint only if needed.** If selected trials show regional failures, select instead by "maximize TNR subject to every cell having recall >= r".
- **Respect resolution limits.** Counts on the current validation split (k < 1 vs k > 1, crossed with log-gamma quartiles):

| gamma quartile | k < 1: n / n_pos | k > 1: n / n_pos |
|---|---|---|
| q1 | 4001 / 2188 | 999 / 528 |
| q2 | 4003 / 1974 | 997 / 562 |
| q3 | 3975 / 1308 | 1024 / 398 |
| q4 | 4037 / 1163 | 963 / 334 |

Only about 20% of samples have `k > 1`, because k was sampled log-uniformly over [1e-4, 10]. The smallest cell has 334 positives, so its recall is resolved only to about ±0.5%. Use coarse cells and a minimum positive count per cell. If `k > 1` matters for calibration, the remedy is more samples there (T11), not a different metric.

## Unchanged and open points

- **Training loss.** It stays BCE: smooth, a proper scoring rule, and differentiable. D and E select models; they are not trained on directly. Class weighting becomes largely redundant, because `tau` absorbs prior shifts. It can enter the search space as an explicit choice. Recall-targeted losses (asymmetric or focal losses, pAUC surrogates) are a later option only if a gap remains.
- **Feasibility-loss use.** That application needs a well-behaved margin: gradients that point toward feasibility, no saturated plateaus, and no spurious feasible islands. D and E do not measure this. Check it separately on final candidates. The boundary margin `F - log nu_b` is a log-maturity distance; the unconstrained models' logits are not.
- **Reporting.** Keep reporting log-loss, MCC and per-class errors.

## Implementation

- **Code.** `src/debbirth/evaluate/operating_point.py` holds the definitions: `high_recall_metrics`, `order_statistic_index`, `frozen_threshold`, `regional_recall` and `operating_point_report`. Every threshold is the largest positive score strictly below an order statistic, so tied positive scores never push the realized misses above the allowance.
- **Metrics.** `BinaryMetrics` has five new fields:
  - `recall_target` (r);
  - `tnr_at_recall` (D);
  - `pauc_recall` (E);
  - `recall_threshold` (`tau_r`, a logit);
  - `tpr_at_threshold` (the recall achieved at `tau_r`).

  `metrics_from_predictions` computes them from the logits passed as `scores`. Without scores, it falls back to logits recovered from the probabilities, which lose resolution where float32 sigmoids saturate. Older metric JSON files still load; the new fields read as NaN.
- **Configs.** `TrainGPConfig` and `TrainDEBBirthNetConfig` have `recall_target` (default 0.99) and `threshold_delta` (default 0.05). They define the objective, so they are fixed by the base config and are not searchable.
- **Run outputs.** Both trainers write `metrics/operating_point.json` for the selected model. It contains `tau_r` with D and E, the frozen threshold (`tau`, `k`, the bound, validation TPR/TNR), and per-cell recall at both thresholds. Cells are k < 1 / k >= 1 crossed with validation log-gamma quartiles; cells with fewer than 200 positives are excluded from the worst cell. `progress.csv` and `history.csv` gain the new metric columns, and the printed table gains a `pAUC` column.
- **Tuning.** `run_search` defaults to `metric="pauc_recall"`. `trials.csv` and `best.json` add D, E, `tpr_at_threshold`, the worst-cell recall at `tau_r`, and the frozen `tau` with its validation TPR/TNR. `best.json` links the selected run's `operating_point.json`. `experiments/tune_{gp,nn}.py --metric tnr_at_recall` selects on D instead.
- **Checks.** Run `python -m experiments.checks.tuning_metrics [--search-dir <search>]`.
