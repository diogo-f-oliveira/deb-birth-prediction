# Development tasks

Last updated: 2026-11-28

## Objective

Develop normalized and critical-boundary birth-feasibility models for both GP and NN, compare them fairly, and use the learned boundary to explore AmP species. Retain the full-parameter four-input models for benchmarking. The scientific motivation is in `docs/next_steps.md`; the equations are in `docs/birth_equations.md`; working conventions are in `AGENTS.md`.

## How to maintain this file

- Read this file at the start of development work. Follow the user's current request; when asked to continue generally, take the first ready task in the order below.
- Keep at most one task marked `IN PROGRESS`. Independent work can proceed when a dependency is blocked, but record why the order changed.
- Task states are `TODO`, `IN PROGRESS`, `BLOCKED`, `DONE`, and `DEFERRED`. Keep the checkbox unchecked until `DONE`. For blocked/deferred tasks, state the reason and the next action that would resolve it.
- Update the affected task before ending a work session: record the result, relevant file/run paths, actual checks, and remaining work. A task is done only when its completion criterion is met; a plan or unexecuted script is not a result.
- Add a brief dated entry to the progress log for completed milestones or decisions that change the plan. Keep detailed results in linked notes or run artifacts rather than growing the log into a transcript.
- Revise dependencies and completion criteria when findings change the approach. Record decisions and their rationale; do not silently drop work or overwrite earlier experimental results.
- Use conda `debbirth` for code execution. Prefer direct scientific checks and small experiments over new test files. Do not create package infrastructure or a general experiment framework just to complete this backlog.
- This file is a development plan, not a request to start every experiment now. Execute the scope of the active user request; no background scheduling is implied.

**Current task:** None. T01-T07, T06A, T06B, T06C, T08A, T08B, T08D, T08E, T08G and T08H are complete (T08D.1 plot pending, lower priority).

**Next action:** T06D before relying on simplified GP exports; T14 audit and T15 bounded boundary variant before finalizing T08; T16A (relabelling with a bracketed solver) and T08 before T09; rerun T08 tuning on the new labels. Follow the active user request. JSON-based tuning (T08B) is available; T08 fixes the final search spaces and budgets.

## Model comparison

**Before final experiments:** the revised GP function set (T06B) and unweighted classifier defaults (T06C) are implemented in the configs; the T08B tuner builds every trial from those JSONs and adds no weighting. These are prerequisites for T09; historical artifacts retain their recorded settings.

| Formulation | GP | NN | Role |
| --- | --- | --- | --- |
| Full-parameter (`full_par`): `(g, k, v_Hb, f)` | Existing gplearn classifier | Existing DEBBirthNet | Historical benchmark |
| Normalized: `(gamma, k, nu_b)` | New unconstrained score | New unconstrained score | Main comparison |
| Boundary: `(gamma, k)` | Learn `F = log(Psi)` | Learn `F = log(Psi)` | Main comparison |

Use `gamma = g/f`, `nu_b = v_Hb/f^3`, and boundary probability `sigmoid((F - log(nu_b))/T)`, with `T > 0`. The four new models are the priority. Historical artifacts provide context; claims about the effect of formulation require comparable data, preprocessing, and training/tuning budgets, or an explicit explanation of the differences.

The target follows the label policy in `AGENTS.md` (2026-11-28):

- Where feasibility can be decided, by the proven bounds or a verified converged solve from any solver, the label is the mathematical answer.
- Points no method decides are labelled infeasible, with an explicit status.
- T16A produces that label set for the existing rows as `reached_birth`, and moves get_lb2's labels unchanged into `reached_birth_get_lb2_controlo26` for CONTROLO'26. Until then, `reached_birth` holds get_lb2's practical labels.

Exact DEB invariance constrains the model construction; it does not guarantee exact reproduction of numerical failure patterns. Use the current generated distribution for the main comparison and reserve AmP-specific evaluation for T12.

## Ordered backlog

### T01 - Verify the working environment and baseline access

- [x] **DONE** | Dependencies: none.
- Locate conda and confirm that repository code executes in `debbirth`. Record Python, NumPy, PyTorch, scikit-learn, and gplearn versions and CPU/GPU availability. Inspect optional tuning dependencies only when needed.
- Check actual accessibility of the processed splits, raw LHS data, and archived model files. Earlier sandbox reads could not access `data/` and `tests/`; determine the current state without restoring or recreating files based on Git's apparent deletions.
- Inspect existing exploratory notebooks before adding another one. Load the archived GP and NN and obtain predictions for a small shared set of valid inputs, preserving feature order and the saved NN scaler.
- **Done when:** a short environment/baseline note records working commands, artifact paths, and whether each baseline loads. Any remaining access or compatibility limitation is explicit. Do not reinstall requirements or launch full training as setup.
- **Result (2026-09-06):** `docs/environment_baseline.md` records the verified `debbirth` environment (CPU execution), data-file access outside the sandbox, existing notebook inspection, and successful inference from both archived models on four shared synthetic inputs. NN inference required explicit `eval()`. No dependencies, datasets, model artifacts, or source code were changed.

### T02 - Audit the data in normalized coordinates

- [x] **DONE** | Dependencies: T01 data access.
- For each supplied split, compute `gamma`, `nu_b`, and `log_nu_b` without changing the source CSVs. Record row counts, invalid/nonpositive values, class counts, ranges, and coverage across `k < 1`, `k = 1`, and `k > 1`.
- Count exact duplicate normalized triples and inspect near-equivalent points using a stated numerical tolerance. Check cross-split overlap and conflicting labels; preserve source-row identity. Do not deduplicate merely because the feature dimension decreased.
- Inspect solver diagnostics and timeout/error frequencies where available. If raw-to-processed linkage is needed, establish a reliable mapping before attributing diagnostics to rows.
- Plot a small set of normalized coverage/boundary slices. Decide whether the existing data suffice for initial training and identify specific gaps, rather than requesting a new dataset by default.
- **Done when:** a reproducible notebook or short analysis plus a saved summary records counts, plots, label caveats, and a concrete reuse/generation decision. Keep the historical splits intact.
- **Result (2026-09-06):** `experiments/audit_normalized_data.py` ran in `debbirth`. `docs/normalized_data_audit.md` and `docs/data_audit/` preserve the report, summaries, hashes, and inspected plots. All 199,989 observations remain distinct after normalization; no cross-split duplicate pairs at either audited tolerance. All split rows map uniquely to the processed/raw source with matching labels and boolean diagnostics. Reuse the splits for initial training. Note sparse gamma extremes, absent exact k=1 LHS points, 65,927 unsuccessful rows, 606 timeout zero placeholders, and one inconsistent timeout message. Full row provenance is under `results/runs/normalized_data_audit/`.

### T03 - Separate formulations, data preparation, and configuration

- [x] **DONE** | Dependencies: T02. Shared foundation and regression follow-up verified.
- Extend the data/schema path with explicit formulation names and feature order. Keep the full-parameter `(g, k, v_Hb, f)` behavior intact.
- Introduce a small formulation module (for example `src/debbirth/formulations.py`) that explicitly separates learned output, boundary margin, and probability. Share the mathematical definitions across GP and NN without forcing their training loops or array backends into one abstraction.
- Separate CSV/split loading and shared feature preparation from NN tensor conversion, device placement, and batching. Shared data preparation should not import model training configurations. Carry labels, source-row identity, and boundary offsets together through selection and shuffling.
- Centralize normalization and `log_nu_b = log(v_Hb) - 3*log(f)`. For boundary training, supply `(gamma, k)` to the learned model and carry `log_nu_b` separately for the fixed comparison. Expose `x_b = gamma/(1+gamma)` as an optional derived feature.
- Specify invalid-input behavior. Apply any learned standardization using training data only. Save formulation and transformation settings with each model; avoid copying transformations across notebooks and training modules.
- Fix split configuration inconsistencies: GP currently ignores `cfg.data_splits`, and trainers assume a validation split. Implement or explicitly reject unsupported modes; never silently substitute another split policy.
- Keep configuration construction/loading free of directory creation. Resolve shared paths in one place and create run directories only when starting/saving a run. Store registered GP primitive and constant names instead of relying on function-object strings from `default=str`; resolve constant values from the code registry.
- Move reusable experiment settings out of hardcoded training-module `__main__` blocks into a small `experiments/` directory. Keep dataclass configs and separate family-specific trainers; avoid a broad framework or unrelated file moves.
- **Done when:** both new representations can be obtained through shared preparation, a direct calculation confirms equivalent original inputs yield identical normalized inputs, the original input path still works, and config loading has no output-directory side effects. Split behavior and settings needed to reconstruct a run are explicit.
- **Result (2026-09-06):** Added `full_par`/`normalized`/`boundary` schemas, shared preparation and output semantics, aligned provenance/offset records, family adapters, pure config/path handling, registered GP serialization, and JSON experiment settings. `docs/formulations_and_data.md` records interfaces and actual checks. Both new representations prepared all 199,989 supplied rows. Direct equivalence/alignment/scaling/config checks and tiny full-parameter GP/NN save/load runs passed, including NN without scaling. Archived predictions and supplied data/model hashes are unchanged. Artifacts and the session check script are under `results/runs/t03_validation/`; its summary identifies the GP run. Boundary training and the new-model pilots remain T04-T06; CPU only was validated.

- **Follow-up (2026-09-07):** At the user's request, GP JSON now selects constants by name only. `CONSTANT_REGISTRY` in `models/gp/constants.py` supplies values. Updated the example, serializer, symbolic example, and documentation; direct checks covered all registry values, JSON round-trip without directory creation, invalid/duplicate/conflicting entries, runtime constant columns, archived predictions, and symbolic substitution. No training or artifact migration was needed.
- **Regression follow-up (reported 2026-09-07; resolved 2026-09-08):** `src/debbirth/models/gp/calibrate.py` now retains the resolved config/output path returned by `save_gp_run` and passes the selected run's data metadata. A direct check exercised all four combinations of saving and explicit test evaluation with a real GP model (population 16, one generation): paths/configs, conditional metric files, provenance, reload predictions, and unsaved behavior passed. The actual finalization function was executed from source with simulated search orchestration/results because Ray and HyperOpt are absent from `debbirth`; no end-to-end search is claimed. Probe, summary, and selected run paths: `results/runs/t03_save_validation/`. The earlier foundation checks remain valid; JSON-based tuning integration remains T08B.

### T04 - Choose the GP implementation approach

- [x] **DONE** | Dependencies: T01; T03 for a small end-to-end prototype.
- Inspect the installed gplearn implementation and current wrapper. Determine separately whether it supports the normalized classifier and the boundary classifier cleanly.
- Prototype the boundary fitness: a tree receives only `(gamma, k)` or their permitted transforms; the fitness uses row-aligned labels and `log_nu_b` in weighted BCE of `(F - log_nu_b)/T`, plus parsimony. Check how subsampling, parallel evaluation, prediction, and saving preserve this alignment.
- Reject approaches that allow maturity into the evolved tree, hide it in the target labels, or depend on fragile implicit row order. Evaluate a small custom extension versus DEAP or another suitable backend if gplearn's interfaces are insufficient.
- **Done when:** a short decision note names the chosen backend(s), explains the tradeoff, and links a working minimal boundary-fitness experiment. Preserve the existing gplearn benchmark without building a general backend abstraction.
- **Result (2026-09-08):** `docs/gp_backend_decision.md` recommends gplearn for all formulations and compares DEAP/PySR benefits and costs. `src/debbirth/models/gp/boundary_prototype.py` uses a raw-output SymbolicRegressor engine with binary labels and separately bound weighted BCE offsets, guarded by an audited backend source contract. `experiments/prototype_gp_boundary.py` passed in `debbirth` on matched 512/128 training/validation rows: serial/two-process agreement, full/65% sample masks, explicit raw/OOB/parsimony recomputation, record shuffling/repeated coordinates, strict ties, monotonicity, scaling and fresh-process reload. Results: `results/runs/2026-09-08T15-45-43-866373_t04_gp_backend/`. No test-set use, dependency installation, full tuning or production integration. T06 must integrate the adapter, intended primitives/constants, exports and explicit final-program selection; gplearn's final selection uses raw loss despite parsimony in tournaments.
- **Documentation follow-up (2026-09-08):** Expanded the decision note with the threshold-to-log-margin representation, sigmoid probability, Bernoulli-to-stable-BCE derivation, class weights/sample masks, parsimony, a worked maturity example and the explicit gplearn metric binding. Confirmed reuse of the existing `full_par` training/tuning as the historical benchmark; matched-budget retraining would be a separate experimental choice. Checked equations against the prototype and reviewed the content/diff; no code or model runs changed.

### T05 - Implement normalized and boundary neural networks

- [x] **DONE** | Dependencies: T03. Uses the fixed-offset representation documented by T04.
- Extend the existing NN configuration/training path to support the normalized three-input score and the two-input `F(gamma, k)` output. Compute boundary logits outside the learned network using the fixed maturity offset and positive temperature.
- Keep input preprocessing configurable and recorded. The final `F` output must be unrestricted in sign; positivity applies to `Psi = exp(F)`, not to `F`.
- Save and load formulation, feature settings, scaler, weights, and temperature. Expose the boundary margin and critical maturity for analysis as well as birth probabilities.
- No-scaling tensor conversion and saving/loading with no scaler were completed in T03. Still return inference-loaded models in evaluation mode so dropout is inactive by default.
- Make checkpoint selection explicit: final epoch or best validation checkpoint, with the metric and selected epoch recorded. Save metrics corresponding to the saved weights. Keep historical reproduction settings available.
- Run a small training experiment for each new formulation. Check finite loss/probabilities, prediction agreement after reload, and that the boundary probability decreases with increasing maturity at fixed `(gamma, k)`.
- **Done when:** both variants train, save, reload, and predict through the existing workflow, with run paths and checks recorded. This task does not require full tuning.
- **Result (2026-09-08):** `docs/nn_formulations.md` documents normalized/boundary NN training, unrestricted F, fixed-offset BCE, preprocessing, positive temperature, original-parameter inference and explicit final/best-validation checkpoint selection. `experiments/validate_nn_formulations.py` passed in `debbirth` on matched 512/128 train/validation rows, including two eight-epoch main runs, no-scaling and optional-feature runs, and synthetic CSV/save-selection probes. Saved metrics match selected weights; fresh-process predictions agree exactly. Alignment, train-only scaling, monotonicity, strict ties, invariance, extreme offsets/logit underflow and archived NN compatibility passed. Artifacts: `results/runs/2026-09-08T16-27-53-838745_t05_nn_validation/`. Existing data, archived artifacts, historical configs and GP tuning source retained identical hashes. No supplied test data, full tuning, GP integration, plotting refactor or dependency installation was involved.

### T06 - Implement normalized and boundary GP models

- [x] **DONE** | Dependencies: T03 and T04.
- Implement both formulations with gplearn as selected in T04 (`docs/gp_backend_decision.md`). For the boundary model, evolve `F(gamma, k)` with the fixed offset outside the tree and a documented positive training temperature. Integrate the prototype's explicit row/mask contract; keep loss normalization separate from tournament parsimony. **Decision (2026-10-02):** keep gplearn's last-generation final-program selection (raw loss); the number of generations is a tuned hyperparameter, analogous to final-epoch NN checkpoints under dropout. Document it; alternative selection policies are T08C, outside T06.
- Use the repository's protected primitives and named constant terminals in the boundary engine rather than the prototype's stock `div`/`log` and `const_range` constants (displayed random constants are rounded). Constant columns must not be mistaken for, or widen, the permitted `(gamma, k[, x_b])` features. Exports used for inference depend on T06D; until then use the executable gplearn program.
- Integrate the revised function set and x_b feature configuration specified in T06B; retain historical primitive definitions for old artifacts. Apply T06C's unweighted defaults to the production boundary loss as well as the normalized classifier.
- Save sufficient settings and the raw expression to reproduce inference. Export readable expressions with the actual feature names and full original-variable feasibility rule, including normalization and `exp(F)` where applicable.
- Keep historical gplearn class/module import paths and primitive definitions available for loading archived artifacts. Confine backend-specific evolution and serialization to the GP implementation; analysis code should not need to access gplearn private attributes.
- Run a small evolution for each formulation. Confirm finite fitness, row alignment, save/load prediction agreement, and numerical agreement between the executable expression and any export used for inference.
- **Done when:** both variants train and produce reusable symbolic models, with short-run artifacts and an example boundary rule. Do not claim simplified expressions preserve protected semantics without checking.
- **Result (2026-10-02):** Implemented in `src/debbirth/models/gp/boundary.py`, `expression.py` and `train.py`; documented in `docs/gp_formulations.md`.
  - **Boundary engine:** `fit_gp_boundary` evolves F with gplearn's SymbolicRegressor and the T04 fixed-offset BCE. It reuses the prototype's audited loss and backend contract. Only `gamma, k[, x_b]` are terminals. It uses registered primitives and named constant columns with no ephemeral constants, unit weights by default, and the configured training temperature. The final program is the last generation's lowest raw loss.
  - **Inference artifact:** `GPBoundaryModel` holds no training context and exposes F, margin, probability and strict `margin > 0`. Normalized/full_par use the existing classifier.
  - **Trainer:** `train_gp_classifier` handles all formulations and accepts explicit row-aligned `prepared` subsets, like the NN trainer. Runs record loss, decision and selection policy. Saved runs add `model/expression.txt`: the exact program with named features/constants, runtime primitive definitions and the original-variable rule.
  - **Exports:** no SymPy simplification; simplified exports remain T06D. The joblib model is the inference artifact, so no text export is used for inference.
  - **Validation:** `experiments/validate_gp_formulations.py` passed on 2,000/500 sampled train/val rows (no test data) for normalized+`x_b`, boundary+`x_b` (T=1) and boundary without `x_b` (T=0.7). It covered independent fitness recomputation for all retained programs (718/575, plus 250 with explicit balanced weights), the final-program policy, permitted terminals/primitives, serial/two-process identity, shuffle alignment, metric context rejection, maturity monotonicity, strict ties, temperature-invariant decisions, saved-metric recomputation, and exact in-process and fresh-process reload. Archived artifacts and source CSVs were unchanged. A one-generation smoke run trained all three formulations through ordinary CSV loading.
  - **Example boundary rule (8 generations, not tuned):** `F = sub(sqrt2, k)`, i.e. `v_Hb < f^3 * exp(sqrt(2) - k)`. It ignores gamma and violates `F(gamma, 1) = 0`; it demonstrates execution only.
  - **Run:** `results/runs/2026-10-02T16-55-47-145588_t06_gp_validation/`. Tuning/temperature remain T08/T08B. A shared original-parameter GP predictor and plotting remain T06A.

### T06A - Unify inference and simplify evaluation

- [x] **DONE** | Dependencies: T03, T05, and T06. Implement alongside those tasks where useful.
- Add a lightweight predictor that bundles the learned model, formulation, feature order, preprocessing, and temperature. Its public inference entry point accepts the original parameters for every formulation; internal prepared-input paths must be explicit to prevent applying transformations twice.
- Return a consistent positive-class probability shape. For boundary models, also expose signed margin and normalized/original critical maturity. Keep low-level model APIs available for training and historical use.
- Separate metric computation from model execution: compute metrics from labels, probabilities, and an explicit decision rule. Collect NN predictions and loss in one batched pass instead of collecting the full input dataset and predicting again. Avoid separate model calls for labels and probabilities.
- Add MCC and the probability metrics needed for the temperature experiments. Keep strict zero-margin classification distinct from any tuned operating threshold; use the same rules across model families.
- Adapt plotting so normalized axes and critical surfaces have correct labels and reference bounds. Remove the assumption that every plot has original-variable `f` and `k` annotations taken from the first row; check slice assumptions where they are needed.
- **Done when:** a small shared input set can be passed through each supported formulation without caller-managed scaling, predictions survive saving/loading, and shared evaluation/plotting works for both original and normalized coordinates. Record direct checks rather than creating a new test suite.
- **Partial implementation with T05 (2026-09-08):** Added `NNPredictor` for all three NN formulations, original-parameter and explicit prepared-input paths, shape-(N,) positive probabilities, boundary margins/critical maturities, and explicit operating-threshold overrides. NN validation now collects loss/predictions in one batched pass; `metrics_from_predictions` separates execution from metrics and adds MCC, log loss and Brier score with historical metric loading retained. Checks are recorded with T05. T06A remains TODO for GP predictor integration, generic execution consolidation and coordinate-aware plotting; no broader framework was introduced.
- **Result (2026-10-02):** Completed the GP and plotting parts.
  - **Shared predictor:** `ParameterPredictor` (`src/debbirth/evaluate/predictor.py`, no backend imports) holds original-parameter parsing, explicit operating thresholds, margins, critical maturity and one-pass `evaluate_prepared`. `NNPredictor` now uses it; its moved methods are unchanged and its outputs match the saved T05 probes exactly.
  - **GP predictor:** `GPPredictor` (`models/gp/predict.py`) gives GP classifiers and `GPBoundaryModel` the same interface. Classifier outputs come from one program execution and equal gplearn's `predict_proba`/`predict`. `load_gp_run` returns a predictor, including for the archived full-parameter GP via its historical schema. `train_gp_classifier` validates through one predictor pass.
  - **Decision rules:** boundary decisions are strict in both families. Score models keep their historical rules (GP `> 0.5`, NN `>= threshold`), which differ only at exactly 0.5.
  - **Plotting:** coordinate-aware (`slice_grid`, `reference_bounds` with verified single-valued slices, normalized labels, `draw_critical_curve`, `update_legend`, `plot_critical_surface` with the analytical k=1 reference). Existing calls keep their output.
  - **Validation:** `experiments/validate_t06a.py` passed on 500 sampled validation rows (no test data) for eight saved models: archived GP/NN, three T05 NN and three T06 GP runs.
    - **Interface checks:** shapes, finiteness and probability ranges; identity of the original-parameter and prepared paths; threshold path; strict boundary decisions and logit = margin/T; and critical maturity in log/exp and original/normalized forms, consistent with the decisions.
    - **Equivalence checks:** scaling invariance for normalized/boundary models (max probability change 7e-16 GP, 0 NN; no decision flips); equality with gplearn APIs; and one-pass metrics reproducing T06's saved validation metrics. The trainer's validation metrics equal the historical evaluator.
    - **Reload and plots:** exact fresh-process reload of all eight predictors. Original, normalized (k=0.3, 3) and critical-surface plots were inspected; a mixed-f slice is rejected. Archived artifacts and source CSVs were unchanged.
  - **Follow-up (2026-10-02):** `train_gp_classifier` now returns its `predictor`, as `train_net` does, so unsaved GP runs need no manual `GPPredictor`. A direct check confirmed that for saved and unsaved normalized/boundary runs, the returned, freshly built and reloaded predictors agree exactly and reproduce the validation metrics.
  - **Run:** `results/runs/2026-10-02T17-07-29-933074_t06a_validation/`. The tuner's test-set evaluation still uses the historical `evaluate_binary_classifier`; JSON-based tuning is T08B.

### T06B - Create and configure the revised GP function set

- [x] **DONE** | Dependencies: T03's registries and shared features; coordinate with T06 production integration. Required before finalizing T08 and running T09 final experiments.
- Implement a separately named function set following `docs/next_steps.md`: remove `max`, square root, inversion, and negation from the new search set. Enumerate the retained operators and their protected semantics; do not silently substitute gplearn's stock protected operators for the repository's definitions.
- Include `x_b = g/(f+g) = gamma/(1+gamma)` through shared feature preparation and explicit experiment configuration. It is a derived feature, not an independent parameter or a reason to expose f to the boundary tree. Retain an otherwise matched without-x_b option for a later ablation if useful.
- Keep historical function sets, primitive definitions, and serialized names available for old models. Removing an operator from the new set does not remove named constants such as sqrt2/sqrt3; state constant choices separately.
- Make the revised set and feature schema selectable in GP JSON experiments and tuning through the existing registries. Use them explicitly for the final normalized/boundary GP experiments; historical full_par artifacts keep their recorded set.
- **Done when:** the named set, resolved operator list, feature order, and constant choices are documented and reconstructable from an experiment config; a small direct/integration check confirms excluded operators cannot be sampled and exports agree with runtime semantics. Link the final configs and actual checks here; no new test framework is required.
- **Result (2026-10-02):** `REVISED_FUNCTION_SET` (`"revised"` in `NAMED_FUNCTION_SETS`, used by the tuner): `add, sub, mul, pdiv, plog, min, cbrt, square, cube, atan` with the repository's protected `pdiv`/`plog`. Semantics, constants (`c1, c2, c3, c1_2, c1_3, sqrt2, sqrt3, c0`, as in the full-parameter example) and feature orders are documented in `docs/formulations_and_data.md`. Configs: `experiments/gp_normalized.json` (`gamma, k, nu_b, x_b`) and `experiments/gp_boundary.json` (`gamma, k, x_b`); `include_x_b=false` is the matched ablation. Historical sets/primitives are unchanged. `experiments/validate_t06bc.py` ran in `debbirth` on 2,000 sampled training rows. The function set resolves from JSON. Over 5 generations x 300 programs, only retained operators were sampled, and all ten were used. Run: `results/runs/2026-10-02T16-16-03-355538_t06bc_validation/`.
- **Criterion change (2026-10-02):** export agreement is moved to T06D at the user's request, because changing the symbolic pipeline is outside this task's scope. The same run measured the existing export against runtime execution and recorded a finding, without asserting it. Of 339 unique programs, 16 disagree on data rows, 18 on data/extreme/tied rows, and 8 are undefined (e.g. `pdiv(x, c0)` parsed as `x/0`). The cause is that `pdiv`/`plog` lose protection and `cbrt` becomes a principal root. `symbolic.py` is unchanged.

### T06C - Make classifiers unweighted by default

- [x] **DONE** | Dependencies: existing family configs; coordinate with T05/T06 and T08B. Required before finalizing T08 and running T09 final experiments.
- Default to ordinary unweighted BCE/log loss for GP and NN across full_par, normalized, and boundary formulations. Use GP `class_weights=None` and NN `use_pos_weight=False` with no active positive-class weight. Class balancing remains an explicit opt-in for historical reproduction or a deliberate separate experiment.
- Inspect every path that can reintroduce weighting: config defaults, shipped experiment JSON, training entry points, the boundary adapter, tuning defaults/overrides, and examples. The T04 prototype currently constructs balanced weights internally; production integration must not inherit that behavior implicitly. Preserve completed prototype results as historical evidence.
- Keep gplearn subsampling/OOB masks intact: removing class balancing means unit class weights, not disabling sample inclusion masks. Compute default loss as a mean over active observations. Record any consequent change to the effective loss/parsimony scale.
- Make validation probability loss and temperature fitting unweighted by default too. Preserve evaluation metrics such as macro-F1 and MCC; these do not require class-weighted training. Explicit weighting must remain visible in the resolved config.
- Preserve archived model/config files and reproduction settings. Mark previous weighted runs as historical or pilot results. Train/tune new final models under the unweighted policy; an older weighted artifact can remain a disclosed historical benchmark, not a matched unweighted run.
- **Done when:** omitted weighting settings resolve to unweighted loss through direct training, JSON/CLI, and tuning paths where available; a small calculation verifies ordinary BCE on active rows, and explicit legacy weighting remains selectable. Record actual checks and resolved settings; do not run final searches as part of changing defaults.
- **Result (2026-10-02):** `TrainGPConfig.class_weights` now defaults to `None`; `"balanced"` or a class mapping remains an explicit opt-in. NN `use_pos_weight=False` was already the default. The shipped `gp_full_par.json` and `nn_{full_par,normalized,boundary}.json` are unweighted; the previous weighted versions are kept as `gp_full_par_balanced.json` and `nn_*_pos_weight.json`. Archived configs record their weighting explicitly, and the archived GP still loads as `balanced` and predicts. Checks in `experiments/validate_t06bc.py` (same run as T06B):
  - Default and JSON resolution: GP configs give `None`, NN configs give `False`.
  - The GP tuner builds trials without `class_weights`. This was checked by static inspection because Ray/HyperOpt are absent.
  - gplearn raw/OOB fitness equals ordinary mean log loss over in-bag/out-of-bag rows with 70% subsampling and with full sampling. Explicit `"balanced"` still equals the weighted mean (max relative error 4e-16).
  - Two-epoch default normalized/boundary NN runs report validation loss equal to unweighted mean BCE.

  **Follow-up (2026-10-02, user-approved):** `TrainGPConfig` now rejects `class_weights` other than `None`, `"balanced"` or a mapping of both classes to finite positive weights. NN configs reject a `pos_weight` set while `use_pos_weight` is false. A direct check confirmed the valid/legacy settings, the rejections, and that all shipped and saved configs load as before. The exceptions are the archived/January GP configs with historical function-object strings, an unchanged limitation; their models still load via `load_gp_run`.

  Unweighted loss changes the loss scale relative to parsimony, so earlier tuned values do not transfer automatically. The T04 prototype still balances internally as historical evidence; the T06 production trainer must not. The T08A CLI loads the same JSON configs and applies no weighting override. JSON-based tuning remains T08B.

### T06D - Make GP symbolic exports agree with runtime semantics

- [ ] **TODO** | Dependencies: T06B. Needed before any symbolic/MATLAB export is used for inference or reported as the model (T06 exports, T09/T12).
- **Problem:** `src/debbirth/models/gp/symbolic.py` maps protected primitives to plain mathematics: `pdiv` to `a/b`, `plog` to `log(a)` and `pinv` to `1/a`. It also maps `cbrt` to SymPy's principal (complex for negatives) root, and gplearn's stock protected `div`/`log`/`sqrt`/`inv` to unprotected forms. `sp.simplify` can then remove expressions whose runtime behavior depends on protection. On the T06B run (`results/runs/2026-10-02T16-16-03-355538_t06bc_validation/`), 16 of 339 revised-set programs disagreed with runtime execution on data rows and 8 exported as undefined. AGENTS.md requires that simplification not silently discard protection semantics.
- Decide the export contract: e.g. keep protected primitives as unevaluated named functions with numerical implementations for an executable export, alongside a readable form whose assumptions are stated. Keep historical readable output available for the archived model, and update the existing symbolic tests only as needed.
- **Done when:** the exported expressions used for inference agree numerically with runtime execution on data and protection-activating inputs, including after simplification. Where the readable form is only conditionally valid, it is labeled as such. The archived model's export behavior is documented.

### T07 - Review and complete the mathematical proof

- [x] **DONE** | Dependencies: `docs/birth_equations.md`. Can proceed independently of model implementation; does not block initial training or tuning.
- Check the assumptions, parameter domain, scaling transformation, and integral expressions in the existing derivation.
- Establish that the viable trajectory family attains every maturity below the proposed critical value, making the feasible maturity set the stated interval.
- Justify why the specified endpoint gives the maximum attainable viable maturity, particularly for `k > 1`. Distinguish a supremum on the strict viable region from a value attained on its limiting boundary.
- Check existence and selection of `lambda_R`. Determine whether uniqueness is required for the characterization and prove it if so; do not assume uniqueness without an argument.
- Confirm both directions of `nu_b < Psi(gamma, k)`, the strict inequality, and the treatment of equality, including the `k=1` case.
- Update `docs/birth_equations.md` with missing arguments and explicit assumptions. If a claim remains unresolved, identify the exact claim and missing argument; do not present the characterization as fully proven or mark this task complete merely because the gap is documented.
- **Done when:** every step leading to `nu_b < Psi(gamma, k)` is justified analytically, with assumptions stated. Numerical experiments are not a substitute for proof and are not required by this task.
- **Scope:** mathematical review only. Implementation checks belong to T03/T05/T06; no DEBtool comparisons, numerical Phi/Psi evaluator, solver retries, or timeout relabeling are required. Complete this review before presenting the full critical-boundary characterization as proven.
- **Result (2026-10-02):** `docs/birth_equations.md` now has a feasibility definition after Eq. (8) and a new section, *Proof of the critical-boundary characterization*. Existing equation numbers are unchanged; new equations are labelled (P1)-(P14). `nu_b < Psi(gamma, k)` is proven in both directions for all k > 0, with strict inequality and infeasible equality.
  - **Checked:** the algebra of Eqs. (9)-(35).
  - **Proved:**
    - Lemma 1: each egg corresponds to exactly one `lambda_b`, and the maturity solution is unique.
    - Lemma 2: growth is positive throughout development.
    - Lemma 3: bounds and regularity of Phi.
    - Lemma 4: S is unimodal, so maturity has at most one maximum, and (8) implies the first hit.
    - Lemma 5: Phi is strictly increasing on viable eggs, via formula (P9).
    - Theorem 1: the case k <= 1 in full.
    - Lemma 6: `lambda_R` exists, with `lambda_R > gamma/(k(1+gamma)-1)`.
    - Theorem 2: the case k > 1 in full (sufficiency, the tangential equality case, and necessity via Lemma C).
    - Lemma C: uniqueness is required, and it is proved. For k >= 1, `D/(lambda_b^2 (2 gamma + 3 lambda_b))` strictly decreases wherever the maturation rate at birth D is nonnegative (P10). So `lambda_R` is the unique zero of D and the viable eggs are exactly `(0, lambda_R)`. The proof uses the variational equation across trajectories (P11)-(P13), with a weight that makes both forcing terms positive.
    - Corollary 3: `k v_Hb < f^3` is necessary; `1 < Psi < 1/k` for k < 1 and `lambda_low^3 < Psi < 1/k` for k > 1, so `sign(log Psi) = sign(1-k)`.
  - **Follow-up (2026-11-29):** Theorem 3 proves `Psi > k^-3` for every gamma when k > 1. It uses Lemmas 7-9, Propositions 5-8 and equations (P18)-(P26). Two steps are finite computer-assisted verifications whose errors all have known directions: `experiments/checks/psi_k3_bound.py` (Proposition 7) and `experiments/checks/psi_k3_cells.py` (Proposition 8). Proposition 6 also proves `Psi > R(lambda_plus)/k` for `gamma < 2/3`.
  - **Checks:** the algebraic identities behind Lemma C (Ṡ, P, (P12), `mP - P_lambda`, E) were confirmed with SymPy in scratch. Throwaway numerical quadratures, approved by the user and not retained, guided the search and catch sign errors only. They are not part of the proof.

### T08 - Finalize the experiment and temperature protocol

- [ ] **TODO** | Dependencies: T02, T05, and T06 pilot runs; T06B and T06C before finalizing the protocol.
- Write the experiment matrix, matched split/subset identities, preprocessing choices, weighting, selection metrics, seed list, and tuning budgets before full training. Use pilot runtime to set practical budgets. Include repeated training seeds and distinguish archived benchmarks from models retrained under the new protocol.
- Require T06B's revised GP function set/feature settings and T06C's unweighted defaults in the final new-model configs. Weighted or old-function-set comparisons must be explicit historical benchmarks or separately identified experiments.
- Use validation macro-F1 for classification model selection unless a documented research reason favors another metric. Report MCC and per-class errors as well. **Update (2026-11-28):** such a reason now exists. Select on the high-recall metrics in `docs/tuning_metrics.md`, implemented in T08E; the tuner now defaults to `pauc_recall`. Reserve test results for the finalized comparison.
- Separate training temperature from post-training calibration. If training temperature is searched, fit each candidate on training data and select using validation data. If fitting a post-training temperature with fixed `F`, minimize validation log loss (state weighting); macro-F1 at the zero-margin threshold cannot select temperature because positive temperature does not move that boundary.
- State whether any extra operating threshold is tuned, and report it separately from the canonical strict `margin > 0` decision. Do not confuse class-weighted scores with calibrated probabilities under the original class prevalence.
- Record whether NN comparison uses the last epoch or a validation-selected checkpoint. Save the resolved experiment settings and selected epoch with each run so the comparison can be reproduced.
- **NN epoch budget (from T08G).** With `best_val_loss`, a longer run is almost never worse on validation, so a search would just pick the most epochs. Fix the budget per formulation in the protocol instead of searching it. Use the same rule for every formulation, for example a budget at which the selected epoch is well before the end. T08G found normalized still improving at 60 epochs. With `final_epoch` (still the default, used by `nn_full_par.json`), overfitting can make longer runs worse, so the budget would become a real trade-off.
- **Re-run the top search configurations on more seeds.** One-seed trial scores are noisy: in T08G the two seeds for one normalized setting differed by about as much as the settings did. After each search, re-train the top 10 configurations by the search objective on 5 training seeds (same splits and data, no test data). Select the configuration with the best mean validation objective, and report its mean and spread across seeds. Count these re-runs in the tuning budget.
- **Done when:** a saved, runnable experiment specification defines the four main models, historical comparison, budgets, selection rules, and temperature treatment without test-data tuning.

### T08A - Add a small shared training CLI

- [x] **DONE** | Dependencies: T03, T05, and T06; use T08 for full-experiment configurations.
- Provide one repository-root module entry point for training, backed by the same Python functions used in notebooks: `python -m src.debbirth.train`.
- Use a small standard-library argument parser. Expose model family (`gp`/`nn`), formulation (`full_par`/`normalized`/`boundary`), an experiment config file, and a few common overrides such as seed, data directory, output directory, and device/workers where applicable. Keep detailed architecture, primitive sets, and search settings in the config file rather than creating a flag for every parameter.
- Define precedence explicitly: defaults, then config, then explicitly supplied CLI overrides. Validate family/formulation compatibility and inputs before expensive work. Save the fully resolved config and invocation with the run and print the output directory and validation summary.
- A training invocation should fit and validate one run. Keep held-out test evaluation explicit and separate from routine training/tuning. Leave experiment grids and hyperparameter search to simple scripts calling the same training functions initially.
- Preserve callable training functions and historical entry points where practical. Do not require installation as a package, add orchestration infrastructure, or implement CLI-only training logic.
- **Done when:** help is useful, a small NN run and a small GP run can each be launched and reproduced from a saved configuration through the CLI, and invalid combinations fail clearly before training. Document actual commands in `README.md`.

Working command:

```text
conda run -n debbirth python -m src.debbirth.train --model nn --formulation boundary --config experiments/nn_boundary.json --seed 42
```

- **Result (2026-10-02):** Implemented `src/debbirth/train.py`. It is an argparse wrapper around `train_gp_classifier` / `train_net` with no training logic of its own.
  - **Inputs and precedence.** `--config` defaults to `experiments/<model>_<formulation>.json`. Precedence is defaults → config → explicit flags.
  - **Overrides.** Runtime and identity settings only: `--seed`, `--data-dir`, `--outdir`, `--run-name`, `--num-workers`, and `--device` (NN only). At the user's direction, hyperparameters including `boundary_temperature` stay in config files.
  - **Output directory.** At the user's direction, the CLI treats a config's `outdir` as provenance: each run gets a fresh directory unless `--outdir` names a new or empty one.
  - **Dry run and record.** `--dry-run` resolves and prints without loading data. Each run writes `cli_invocation.json` (argv, config path and sha256, overrides, reproduce command) next to the trainer's usual files.
  - **NN `run_name`.** NN configs now accept `run_name`, matching GP. The default directory suffix is `DEBBirthBoundaryNet` for boundary runs and `DEBBirthNet` otherwise. Old NN configs load with `None`; the archived model and a January run reload and predict finitely. The field is not used by model construction.
  - **Checks run in `debbirth`:**
    - `--help` reads correctly.
    - Nine invalid invocations exit with code 2 and a clear message before data loading, with no new run directory. The cases were: GP/NN config under the wrong family (both directions), formulation mismatch, `--device` with GP, temperature on a normalized config, NN `input_dim` mismatch, missing config, non-empty `--outdir`, and an unknown formulation.
    - Dry runs of all six shipped configs resolve, with overrides visible in the printed config.
    - The GP path does not import torch.
  - **Small real runs** on the full splits, with `--seed 7` and scratch configs derived from `gp_boundary.json` (population 100, 3 generations, tournament 10, 1 worker) and `nn_boundary.json` (2 epochs, CPU):
    - Original runs: `results/runs/2026-10-02T18-00-29-879113_t08a_cli_gp/` and `2026-10-02T18-00-44-294086_DEBBirthBoundaryNet/`.
    - Reproductions through `--config <run>/train_*_config.json`: `2026-10-02T18-01-07-652664_t08a_cli_gp/` and `2026-10-02T18-01-22-517688_t08a_cli_nn_repro/`.
    - The reproductions gave an identical GP program, identical NN state dict and checkpoint, equal validation metrics, and identical reloaded validation predictions and probabilities for both families.
    - No test-split evaluation was performed.
- **Follow-up (2026-10-03, user request): `--no-save`.**
  - **Behaviour.** The CLI flag trains and validates in memory through the existing `save_run=False` / `save=False` trainer paths. Those paths already create no directory and give the T08D progress logger no file. The CLI prints progress, a summary with `Run directory: not saved (--no-save)`, and a `Saving: off` banner line.
  - **No trainer changes.** The trainers were not modified. All writes in `src/debbirth/` are inside the save paths, which was checked by inspection.
  - **Rejected combinations.** `--outdir` and `--run-name` are rejected with `--no-save` before data loading.
  - **Checks (in `debbirth`):**
    - `--help` lists the flag.
    - Both rejected combinations exit with code 2 and a clear message.
    - CLI GP and NN boundary runs with `--no-save` used the T08A small scratch configs, seed 7 and the full train/val splits. Each printed the progress table and summary.
    - Their validation metrics equal the saved seed-7 T08A runs (GP fp=1237/fn=1328, NN fp=458/fn=186).
    - An in-process `main([..., "--no-save"])` returned `outdir=None` and a working predictor.
    - `results/runs/` and `git status --porcelain --untracked-files=all --ignored` were unchanged across these runs.
    - A saved 1-epoch NN run (`results/runs/2026-10-03T18-48-59-854380_t08a_nosave_saved_check/`) still wrote `progress.csv` and `cli_invocation.json`.

### T08B - Integrate experiment configurations with hyperparameter tuning

- [x] **DONE** (2026-10-04) | Dependencies: T03 for the existing GP path; T05/T06 for the new NN/GP variants. Use T08 for full-experiment search budgets and selection rules. T08A is not required: tuning calls the same Python trainers.
- Load a base experiment JSON through the family dataclass loader. Construct each trial from that base plus sampled overrides; preserve all unsearched settings, including formulation, data paths, split policy, preprocessing, weights, and runtime options. Do not mutate the base config between trials.
- Keep search-space definitions in small Python experiment scripts initially, using the existing Ray/HyperOpt approach where suitable. Avoid embedding executable distributions in ordinary training JSON or introducing a general configuration framework. Inspect optional tuning dependencies in `debbirth` before executing a tuning check.
- Map sampled values to actual config fields explicitly. Compute dependent parameters such as tournament size, crossover probability, and mutation shares before validating the resolved trial config. Reject unknown or unused override keys instead of silently ignoring `gp_config_params`; use the same resolution when rerunning the selected trial.
- Use registered primitive and constant names for fixed settings and categorical choices between alternative lists. Resolve names through the existing registries when constructing each trial; do not add separate tuning-only definitions.
- Carry T06B's revised function set and x_b settings into the final GP base configs. Follow T06C's unweighted defaults; do not hardcode balancing when constructing or rerunning trials. Preserve and record any explicit weighting override.
- Preserve matched data/subset identities and use validation data for selection. Follow T08 for training-temperature searches versus post-training calibration; held-out test evaluation stays explicit and separate from the search.
- Save the base configuration, search specification/script identity, search seed/budget/objective, sampled trial parameters, and fully resolved ordinary training JSON for each trial. The selected run must retain its resolved output path, model/scaler state, metrics, and data/code provenance and be reproducible without invoking the tuner.
- **Done when:** tiny GP and NN tuning runs exercise fixed settings, sampled overrides, dependent parameters, and named constant/function choices as applicable; selected artifacts reload consistently, and a selected run can be reproduced from its saved training JSON with matching data and seed. Record actual commands, resolved configurations, and validation results without full tuning or a new test framework.
- **Gap before T08B (2026-09-07):** The existing GP tuner constructs configs independently of the JSON examples, uses hardcoded named function/constant sets, and ignores extra GP configuration overrides. No JSON-based tuning integration or end-to-end tuning verification is claimed yet. The best-model saving regression was corrected separately under T03 on 2026-09-08.
- **Result (2026-10-04):**
  - **Environment.** Ray 2.58.0 and HyperOpt 0.3.0 are now installed in `debbirth` (they were absent in September) and listed in `requirements.txt`.
  - **Module.** `src/debbirth/tuning.py` serves both families:
    - `resolve_trial(base_cfg, family, params)` maps every key explicitly. It computes the dependent parameters: `tournament_fraction` gives the tournament size; the operator group `p_reproduction`, `p_mutation_total`, `mutation_u1`, `mutation_u2` gives crossover and Dirichlet mutation shares (the transform moved from `calibrate.py`); NN `n_layers`/`width` give `hidden_dims`.
    - It resolves named function/constant sets through the registries; `NAMED_CONSTANT_SETS` is new, including `extended_c0`, the set used by the shipped configs.
    - It rejects unknown, conflicting, incomplete and tuner-managed keys (`seed`, data settings, `outdir`, `run_name`), and checks operator probabilities.
    - `run_search` checks the space and resolves a sample before starting Ray, loads data once, and passes only train/val to trials.
  - **Outputs** (user decisions: every trial is a full saved run, and the selected trial is not retrained):
    - every trial is a normal run under `results/tune/<ts>_<name>/runs/<trial_id>/`, plus `trial.json`;
    - the search directory holds `search.json` (base identity and resolved settings, script hash, space, objective, budget, seeds, versions), `run_metadata.json`, `base_config.json`, `trials.csv` and `best.json` (with the CLI reproduce command).
  - **Base snapshot.** Trials reload the base from `base_config.json` rather than receiving a pickled config. Unpickled gplearn primitives are copies that the registry cannot identify; the first tiny GP search failed for this reason before the fix.
  - **Example spaces.** `experiments/tune_gp.py` and `tune_nn.py` hold example spaces as starting points for T08.
  - **Old tuner removed.** `calibrate.py` is deleted at the user's request. The T06C class-weight check in `experiments/validate_t06bc.py` now inspects `tuning.py`.
- **Checks (in `debbirth`, full train/val splits, no test data):**
  - **Direct `resolve_trial` checks:**
    - 14 rejection cases;
    - the derived tournament size and operator probabilities match the formulas;
    - named sets resolve to registered names, and `hidden_dims` comes from `n_layers`/`width`;
    - base configs are unchanged after 200 resolutions, and explicit base weighting is preserved;
    - the example spaces resolve 20 random samples against all six shipped configs.
  - **Tiny GP search** `results/tune/2026-10-04T11-35-31_t08b_gp_check/` (boundary; population 100, 3 generations; 4 trials, 2 concurrent):
    - fixed entries, sampled keys, the operator group and a named `constants` choice were exercised;
    - all trials completed, and the saved configs match the sampled values (e.g. tournament 13 = int(100 x 0.13), crossover 0.49).
  - **Tiny NN search** `results/tune/2026-10-04T11-37-05_t08b_nn_check/` (normalized; 2 epochs; 4 trials) also completed, including `n_layers`/`width`.
  - **Reload.** Both selected trials reload, and their re-evaluated validation metrics equal the saved ones.
  - **Reproduction** through the CLI from the saved training JSON (`results/runs/*_t08b_gp_repro`, `*_t08b_nn_repro`): identical GP program, identical NN state dict and checkpoint, equal validation metrics, and identical predictions.
  - The updated `check_config_resolution` passes.
- **Limitations.**
  - With concurrent trials, HyperOpt's proposal sequence depends on completion order, so a search is not exactly repeatable. Individual trials are.
  - Ray prints worker-shutdown stack noise on Windows at the end of a search; results are unaffected.

### T08C - Consider GP final-program selection as a hyperparameter

- [ ] **TODO (proposed)** | Dependencies: T06 and T08B. Not required for T06; the default stays gplearn's last generation.
- The default policy keeps the last generation's best raw-loss program, with the number of generations tuned. This mirrors final-epoch NN checkpoints under dropout. Alternatives include selecting across generations or among final-generation candidates by validation loss/macro-F1, or by parsimony-penalized fitness. They change model selection and need retained programs, so treat them as an explicit tuning choice, not a silent default.
- If pursued, compare policies on validation data only with matched budgets. Record the policy, metric and selected generation with each run, and keep the last-generation policy as the reference.
- **Done when:** a recorded decision either keeps last-generation selection with rationale, or implements a selectable policy that resolves in configs/tuning and is validated on a small run.
- **Discussion (2026-11-28, no decision yet):**
  - **The best program is lost.** The user reports that the best program is lost at least once in most runs. Evolution also often stagnates with no further improvement; diversity is tracked in T08F.
  - **gplearn behaviour,** from reading the installed `genetic.py`:
    - there is no elitism;
    - with `low_memory=False`, gplearn sets programs that are not ancestors of the current population to `None`, so a lost best program is not retained;
    - the final `_program` comes from a `fitness` list computed before `_verbose_reporter` runs.
  - **Leading option:** best program across generations by raw training loss (option B). It never does worse than the last generation on training loss and uses no validation data. It has to keep its own reference to the best program in the generation hook.
  - **Possible elitism:** an opt-in hook that copies the best-so-far program into the worst slot. It is exact here because `max_samples=1.0` and parsimony is fixed. It would change the hook's "must not change evolution" contract, so it must be explicit and off by default.
  - **Not chosen:** selecting a generation on validation E, because E rests on about 84 positives and an argmax over generations exploits that noise.
  - **Alternative backend.** The user considers gplearn limiting and may move to DEAP (Notion task "Algorithmic improvements to GP"). Keep gplearn-specific work small.

### T08D - Log validation progress at every training step

- [x] **DONE** (2026-10-03; subtask T08D.1 remains TODO) | Dependencies: T05, T06 and T08A. Should precede the T09 runs, so their training histories are comparable across families. Requested by the user on 2026-10-03.
- **Goal:** track how GP and NN models learn by logging validation performance at every step: one GP generation or one NN epoch. During the run, each step is printed and written to a file in the run directory, so progress is visible while it trains. Training loss is not the target; existing training-side columns may stay but nothing new is added for them.
- **Current state:**
  - The NN already evaluates validation loss and metrics every epoch and prints a short line. It writes `history.csv` only when the run ends.
  - The GP evaluates nothing on validation until the run ends. gplearn's verbose table and `history.csv` show the raw (unpenalized) training loss of the best program and of the population average. Parsimony affects only tournament selection. `history.csv` is also written only at the end.
- **Shared step record**, with the same column names for both families:
  - `step`, step kind (`generation`/`epoch`), elapsed wall time;
  - unweighted validation BCE on the logit scale, computed identically for all formulations. For the boundary model this is BCE of `sigmoid((F - log nu_b)/T)` with the validation offsets. If class weighting is explicitly enabled, the unweighted value stays the common column;
  - the existing `BinaryMetrics` validation fields, including macro-F1, per-class F1, MCC, AUROC and AP.

  Family-specific columns follow the shared ones: best and average program length for GP; existing columns such as `train_loss` for NN.
- **Printed output:** one compact line per step in the same format for both families, showing step, validation loss, macro-F1, MCC and per-class F1. GP adds the best program's length. Keep it readable over long runs.
- **Saved output:** a progress CSV in the run directory. Write the header at the start and append and flush one row per step, so the file can be followed live and an interrupted run keeps its completed steps.
  - This requires resolving and creating the run directory before training, not at save time. Keep failed or interrupted runs identifiable (see T09).
  - With saving off, print only.
  - Decide whether the progress file replaces or complements the existing `history.csv`. Update `docs/gp_formulations.md`, `docs/nn_formulations.md` and `docs/usage_guide.md` accordingly.
- **GP mechanism:**
  - At each generation, evaluate on validation the best program selected by gplearn's own rule (lowest raw training loss in that generation). This is the program the run would return if it stopped at that generation, so the curve can be read directly for choosing the number of generations (see T08C).
  - Evaluate through the inference path (`GPPredictor` / `GPBoundaryModel` semantics), never through the fit-bound boundary metric.
  - Possible hooks:
    - override gplearn's per-generation `_verbose_reporter`. It is private, so add it to `check_backend_contract`, and make sure it runs regardless of the gplearn verbose level;
    - or step generations with `warm_start`. This uses public API, but first confirm it produces exactly the same programs as a single run.
  - Logging must not change evolution: the final program must be identical with logging on and off.
- **NN:** keep the existing per-epoch validation pass. Stream it to the progress file and align the column names and printed format with GP. Do not add a full-pass training evaluation.
- **Scope:** keep the logic in the existing trainers (`train_gp_classifier`, `train_net`), so the CLI, notebooks and tuning inherit it. Allow quiet or less frequent logging where needed, for example inside Ray trials. Reporting intermediate validation to the tuner is outside this task; consider it in T08B.
- **Done when:**
  - small GP (normalized and boundary) and NN runs print one line per step and write a progress file that updates during the run;
  - the final row matches the saved validation metrics;
  - the final GP program is unchanged with logging on and off;
  - an interrupted run keeps its completed rows;
  - the per-step overhead is recorded.
- **Result (2026-10-03):**
  - **Shared logger.** `src/debbirth/evaluate/progress.py` holds `ProgressLogger`, `bce_from_logits` (float64, stable for infinite logits) and `progress.csv`.
  - **GP hook.** `gp/generation_hook.py` adds a mixin to `DEBBirthSymbolicClassifier` and the new `BoundaryEngine` (a `SymbolicRegressor` subclass). The mixin routes gplearn's per-generation `_verbose_reporter` call to a callback.
    - The override replaces gplearn's reporter rather than calling it, so its source is not part of the contract.
    - The calling side, `BaseSymbolic.fit`, was already audited. `fit_with_generation_callback` runs `check_backend_contract` and temporarily sets `verbose` to at least 1 so the hook fires.
  - **GP validation.** `gp/progress.py` scores the generation's lowest raw-loss program (gplearn's own `np.argmin` rule) through `GPPredictor`, which gained an optional `program`. Boundary rows use a `GPBoundaryModel` around that program. Nonfinite validation outputs record a NaN row instead of stopping evolution.
  - **NN.** `evaluate_pytorch_binary_classifier(..., return_bce=True)` also returns the shared BCE. `train_net` logs through the same logger and keeps `train_loss`/`val_loss` as NN-specific columns.
  - **Run directories and config.** Both trainers create the run directory before training. `progress_every` (default 1; 0 off) was added to both configs. `calibrate.py` trials run with logging off unless verbose.
  - **`history.csv`.** Kept unchanged; it is complemented, not replaced.
  - **Docs.** Updated `docs/usage_guide.md` (new section 5.7), `docs/gp_formulations.md`, `docs/nn_formulations.md`, `README.md` and `AGENTS.md`.
- **Checks (in `debbirth`, full train/val splits, seed 7, no test data):** runs are in `results/runs/2026-10-03T18-0*_t08d_*`.
  - **GP normalized and boundary** (population 150, 5 generations, the shipped configs with `verbose=1`):
    - one line and one CSV row per generation;
    - the final program and validation metrics are identical with logging off;
    - the final row equals `metrics/val_metrics.json`, and `val_bce` equals sklearn `log_loss`;
    - `best_length` matches gplearn's `history.csv`.
  - **NN normalized and boundary** (3 epochs, CPU, `best_val_loss`): the selected epoch's row equals the saved metrics. `|val_bce - val_loss|` is at most 6e-9 when unweighted.
  - **`progress_every=2`** logs steps 2, 4 and 5.
  - **Interruption.** A CLI GP boundary run (`t08d_interrupt`) was watched growing from 0 to 4 rows and then killed; the 4 completed rows remained.
  - **Archived GP.** It still loads and predicts with the changed class.
  - **Overhead.** Validation scoring takes about 0.05-0.06 s per generation on 20k validation rows, against generation times of 2-4 s at this small population (about 1-3% of wall time).
- **Limitation.** An interrupted run's directory has only `progress.csv`; configs and metadata are still written at the end.
- **Follow-up (2026-10-03, user request):**
  - **Training loss.** `train_loss` is now a shared column for both families. GP: the best program's raw training loss (gplearn `best_fitness`). NN: the running epoch mean. The two are not strictly comparable, which the user accepts.
  - **Printout.** An aligned ASCII table replaces the key=value line. It has a run banner, a header repeated every 25 rows, `*` for a new best validation loss/macro-F1 (compared at printed precision), elapsed time/ETA, and a closing best-values summary.
  - **Checks.** The GP `train_loss` column equals gplearn's `best_fitness` exactly. All earlier checks (identical programs on/off, final row equals saved metrics, NN `val_bce` vs `val_loss`) passed again. A synthetic logger run rendered nonfinite/inf rows and the repeated header correctly.
- [ ] **Subtask T08D.1 - Validation-curve plot (lower priority)**
  - Add a small function in `src/debbirth/plot/` that reads one or more progress files and plots validation loss and selected metrics against the step number or wall time, for either family.
  - Not required for T08D to be done.

### T08E - Application-driven tuning metrics

- [x] **DONE** (2026-11-28) | Dependencies: T08B (tuner), T08D (shared metrics/progress). Feeds T08's selection rules and T09.
- **Rationale.** The models will be deployed in DEB calibration and as a feasibility loss for NN training. False rejections must be rare, and the model must be reliable across the whole LHS domain, so `f1_macro` and precision are unsuitable objectives. `docs/tuning_metrics.md` gives the definitions, the threshold procedure and the reasoning.
- **Metrics.** Add, as `BinaryMetrics` fields so `run_search` can select them:
  - D: specificity at a fixed feasible recall, `TNR(tau_r)`;
  - E: partial AUROC over feasible recall in `[r, 1]`.

  Compute both from the validation scores, with `tau_r = s_(floor((1-r) n_pos))` and the strict `s > tau` rule. Compute E directly; sklearn's `max_fpr` truncates the wrong axis. Make `r` configurable, default 0.99. Also record `tau_r` and the TPR achieved.
- **Objective.** E at `r = 0.99` is the primary candidate, with D as the simpler alternative. Compute `tau` per trial on the full validation set; do not halve it.
- **Frozen threshold.** For the selected model, choose `tau = s_(k)` with the largest `k` such that `BetaInv(1-delta; k, n_pos+1-k) <= 1-r` (the current split gives `k = 70` for `r = 0.99`, `delta = 0.05`). Save `tau`, `k`, `r` and `delta` with the run. Report test TPR/TNR at the frozen `tau`, separately from the canonical `margin > 0` decision.
- **Regional diagnostics.** Report recall per `(log gamma, k)` cell at the global `tau`, plus the worst cell, using coarse cells with a minimum positive count. Promote this to a selection constraint only if selected trials show regional failures.
- **Out of scope.** The training loss stays BCE. Margin quality for feasibility-loss use (gradient direction, saturation, spurious feasible islands) is a separate check on final candidates.
- **Done when:** D, E, `tau_r` and per-cell recall are computed in the shared evaluation code and selectable as tuning objectives. A tiny GP and NN search runs with E as the objective. A selected run saves the frozen threshold and its bound parameters. One direct check confirms D/E on a hand-computable example and their invariance to a post-hoc temperature.
- **Result (2026-11-28):**
  - **Module.** `src/debbirth/evaluate/operating_point.py` holds D, E, `tau_r`, the order-statistic frozen threshold and regional recall. Thresholds are the largest positive score strictly below an order statistic, so tied positive scores cannot raise the miss count above the allowance. E is the exact integral of the step ROC curve over recall `[r, 1]`.
  - **Metrics.** `BinaryMetrics` gains `recall_target`, `tnr_at_recall`, `pauc_recall`, `recall_threshold` and `tpr_at_threshold`, computed from logits in GP final/progress evaluation, `ParameterPredictor.evaluate_prepared` and NN validation. Older metric JSON files still load.
  - **Configs.** Both training configs gain `recall_target = 0.99` and `threshold_delta = 0.05`; they are not searchable.
  - **Run outputs.** Both trainers save `metrics/operating_point.json`: `tau_r`, the frozen threshold (`tau`, `k`, bound, validation TPR/TNR) and per-cell recall at both thresholds (k < 1 / k >= 1 by log-gamma quartile, minimum 200 positives). The progress table prints `pAUC`.
  - **Tuning.** `run_search` defaults to `pauc_recall`. `trials.csv`/`best.json` add D, E, worst-cell recall and the frozen threshold; the tune scripts accept `--metric`.
  - Regional promotion to a selection constraint was not needed yet and is not implemented.
- **Checks** (`experiments/validate_t08e.py`, now `experiments/checks/tuning_metrics.py`, in `debbirth`):
  - **Definitions.**
    - Hand example: D = 0.5, E = 0.25, tau = 2, TPR = 0.8.
    - 30 random cases (10 with ties) match brute-force D/E; they are unchanged by a 2.5x score rescaling (post-hoc temperature), and only tau scales.
    - `k = 70` for `n_pos = 8455`.
    - In 2,000 simulated repetitions, the frozen tau kept true recall >= 0.99 in 96.5% of cases (target >= 95%).
  - **Tiny searches** with E as the objective, 3 trials each, train/val only:
    - GP boundary (population 100, 3 generations): `results/tune/2026-11-28T00-47-15_t08e_gp_check/`. Best pAUC 0.558, D 0.656; frozen tau -1.31 (k = 70, val TPR 0.9917); worst cell recall at `tau_r` 0.953 against a global 0.990.
    - NN normalized (2 epochs): `results/tune/2026-11-28T00-48-39_t08e_nn_check/`. Best pAUC 0.946, D 0.968.
  - **Reload.** Reloaded selected runs reproduce their saved `operating_point.json` exactly. The NN epoch-loop metrics equal the predictor's.
  - **Existing scripts.** `validate_gp_formulations` and `validate_nn_formulations` pass after passing logits to their comparisons. `validate_t06a`'s assertion was updated the same way but not rerun. Archived GP/NN metric JSON files load.

### T08F - Measure GP population diversity

- [ ] **TODO** | Dependencies: T08D (generation hook and `progress.csv`). Requested by the user on 2026-11-28. It informs T08C and any later diversity mechanism or backend change.
- **Goal:** tell whether GP stagnation comes from a loss of diversity (takeover by copies of a few programs) or from a loss plateau with a diverse population. Measure only; diversity mechanisms such as immigrants, duplicate replacement or islands are separate follow-ups.
- **Per-generation columns** in `progress.csv`, computed in the existing hook from the population:
  - genotypic: fraction of unique programs by expression string, and the share of the most common program;
  - phenotypic: fraction of distinct raw training-fitness values (rounded), and optionally the fraction of distinct output signatures on a fixed, seeded subsample of training rows. Syntactically different programs such as `x` and `x + 0` can be the same function, so phenotype is the more meaningful measure;
  - size: mean and spread of program length, as a bloat indicator.
- **Constraints:**
  - It must not change evolution: the final program must be identical with the measure on and off.
  - Record the per-generation overhead, and add a config switch if the phenotypic measure is costly.
  - Never use validation data.
- **Done when:** small normalized and boundary GP runs write the columns, the final program is unchanged with them on and off, and one longer run is inspected to see whether diversity collapses before training loss stagnates.

### T08G - Improve the NN training schedule

- [x] **DONE** | Dependencies: T08B (tuner), T08D (`progress.csv`). Requested by the user on 2026-11-28. Independent of T15; fixes NN search ranges for T08 and must be done before T09.
- **Motivation:** NN training uses AdamW at a constant learning rate for a fixed 50 epochs (100 for `full_par`). With 2-4 inputs and about 160k training rows, the limit is more likely optimization than overfitting, and a schedule often matters as much as the architecture.
- **Diagnose first:** compare `train_loss` and `val_loss` in existing NN `progress.csv` files (T08B/T08E checks and T05 runs). Note whether validation loss is still falling at the last epoch and how noisy it is. This shows whether the budget, the step size or capacity is the limit.
- **Implement** as `TrainDEBBirthNetConfig` fields whose defaults reproduce current training exactly:
  - `lr_schedule`: `"constant"` (default), `"cosine"` (decay to a configurable fraction of `lr`, optional linear warmup) and `"onecycle"`. Step per batch or per epoch, documented. Avoid `ReduceLROnPlateau` by default because it lets validation data steer training; if added, record that it does.
  - Optional gradient-norm clipping (default off).
  - Save the schedule and per-epoch learning rate (an `lr` column in `progress.csv`) with each run.
- **Interactions:** with `best_val_loss`, a decaying schedule usually puts the selected epoch near the end; record the selected epoch. The epoch budget and schedule must stay comparable across formulations for T09.
- **Tuning:** add the schedule, epoch budget and wider batch sizes to `experiments/tune_nn.py`. Keep the budget recorded so sample-efficiency comparisons (T10) stay matched.
- **Done when:** the options exist with unchanged default behavior (one direct check that a default run reproduces the previous `progress.csv`), and short normalized and boundary runs compare constant and scheduled training at the same epoch budget on validation. Findings and the chosen defaults/search ranges are recorded here.
- **Result (2026-11-28):**
  - **Diagnosis.** The existing tuner runs are two-epoch checks, so the curves came from the T08H comparison (30 epochs, full data). Training and validation BCE were almost equal in every run, so nothing overfit. Normalized validation BCE was still falling by about 0.01 every three epochs; boundary BCE was flattening with about ±0.001 noise. Both point to optimization and budget limits, not regularization.
  - **Implemented** in `TrainDEBBirthNetConfig` and `train_net`: `lr_schedule` (`constant` default, `cosine`), `warmup_epochs` (linear, both schedules), `min_lr_fraction` (cosine floor) and `grad_clip_norm`, stepped per batch by `train.lr_factor`. `progress.csv` gains an `lr` column; `run_metadata.json` records the schedule. Constant with no warmup creates no scheduler. OneCycle was not added, being essentially warmup plus cosine with cyclic momentum. `ReduceLROnPlateau` was not added because it lets validation steer training. Documented in `docs/nn_formulations.md`.
  - **Checks.** Default runs gave identical histories, selected epochs and weight hashes on commit `7ded070` and the new code. Direct checks: `lr_factor` values at warmup, midpoint and end; the logged `lr` matched the formula for a 6-epoch cosine run; invalid settings rejected; archived config loads as constant; a large clip norm leaves training unchanged and a tiny one changes it; the tuner resolves the new keys. Run: `results/runs/2026-11-28T15-26-32-976316_t08g_checks/`.
  - **Comparison** on full train/val (no test data): `[32, 32]`, no dropout, batch 256, weight decay 1e-4, 60 epochs, `best_val_loss`, T = 1, seeds 42/43. Cosine runs use 2 warmup epochs and a floor of 0.01. Run: `results/runs/2026-11-28T15-27-03-761231_t08g_compare/` (`summary.json`, script copy). Values are seed 42 / 43.

    | Formulation | Variant | Val BCE | `tnr_at_recall` | `pauc_recall` | MCC |
    | --- | --- | --- | --- | --- | --- |
    | normalized | relu, constant 1e-3 | 0.2883 / 0.3005 | 0.629 / 0.628 | 0.565 / 0.545 | 0.749 / 0.767 |
    | normalized | relu, cosine 1e-3 | 0.3216 / 0.3157 | 0.596 / 0.608 | 0.525 / 0.537 | 0.719 / 0.740 |
    | normalized | relu, cosine 3e-3 | 0.2581 / 0.2838 | 0.682 / 0.654 | 0.605 / 0.555 | 0.779 / 0.756 |
    | normalized | silu, cosine 3e-3 | 0.2989 / 0.3237 | 0.621 / 0.580 | 0.531 / 0.503 | 0.759 / 0.739 |
    | boundary | relu, constant 1e-3 | 0.2023 / 0.2019 | 0.949 / 0.943 | 0.823 / 0.814 | 0.956 / 0.957 |
    | boundary | relu, cosine 1e-3 | 0.2034 / 0.2017 | 0.942 / 0.955 | 0.827 / 0.830 | 0.953 / 0.958 |
    | boundary | relu, cosine 3e-3 | 0.2014 / 0.2014 | 0.962 / 0.959 | 0.831 / 0.826 | 0.960 / 0.961 |
    | boundary | silu, cosine 3e-3 | 0.2029 / 0.2028 | 0.946 / 0.946 | 0.814 / 0.819 | 0.953 / 0.954 |

  - **Interpretation.**
    - A cosine schedule helps only with a higher peak rate. Cosine at 3e-3 was best for both formulations and both seeds on validation BCE and `tnr_at_recall`. Cosine at the same 1e-3 was worse than constant for normalized, because decaying an already small rate slows progress.
    - Normalized is still far from converged at 60 epochs: the selected epoch is 56-60, training BCE equals validation BCE, and the gap between seeds is large. It needs a larger budget or rate. Whether capacity also limits it is untested here.
    - Boundary is close to a plateau. Doubling the budget from 30 to 60 epochs and scheduling improved MCC from about 0.950 to 0.961. Its BCE includes the fixed-T term, so the absolute value has a floor above zero.
    - SiLU stayed behind ReLU at the same schedule, consistent with T08H.
  - **Search space.** `experiments/tune_nn.py` adds `lr_schedule: choice(["constant", "cosine"])` and batch size 1024. The search's `lr` range of 1e-4 to 1e-2 already covers 3e-3. Warmup and the cosine floor come from the base config (defaults 0), not the search.
  - **Epoch budget.** It was deliberately not made a search dimension. With `best_val_loss` selection a longer run is almost never worse on validation, so the search would favour the largest budget and only measure cost. The budget is a protocol choice for T08 and must stay matched across formulations for T09/T10. The shipped NN configs use 50 epochs; these results suggest that is too few for normalized.

### T08H - Make the NN activation configurable

- [x] **DONE** | Dependencies: T08B (tuner). Requested by the user on 2026-11-28. Independent of T15 and T08G; must be done before T09 so the activation enters the final search spaces.
- **Motivation:** ReLU makes the learned score and `F(gamma, k)` piecewise linear, while the true `log Psi` is smooth. A smooth activation may reach lower error with fewer parameters, which also helps inference cost. This is a hypothesis to test, not an established gain.
- **Implement:**
  - `DEBBirthNetConfig.activation` with default `"relu"`, so archived and existing NN runs load and predict unchanged. The activation has no parameters, so the state-dict layout is unchanged; saved configs record the activation.
  - Options: `"relu"` (baseline) and `"silu"` (recommended candidate). Add `"tanh"` only with a matching Xavier/Glorot init, so the init follows the activation; record the init used.
  - Reject unknown names at config construction.
- **Tuning:** add `activation: tune.choice(["relu", "silu"])` to `experiments/tune_nn.py`.
- **Done when:** default runs and archived-model predictions are unchanged, a SiLU run saves and reloads with identical predictions, and short normalized and boundary runs compare ReLU and SiLU on validation at matched settings. Record the findings here.
- **Result (2026-11-28):** `DEBBirthNetConfig.activation` (`relu` default, `silu`, `tanh`) in `models/nn/config.py` and `structure.py`. relu/silu use Kaiming-uniform (ReLU gain), tanh Xavier-uniform (tanh gain), for every linear layer. `activation` is a tunable NN net field, and `experiments/tune_nn.py` chooses `relu`/`silu`. Documented in `docs/nn_formulations.md`. Checks:
  - Small normalized and boundary default runs (3,000/1,000 rows, 4 epochs) gave identical loss histories, selected epochs and weight hashes on the pre-T08H commit `cc9c128` and the new code. The archived NN still reproduces its reference probabilities.
  - SiLU and tanh runs of both formulations saved the activation and reloaded with identical predictions. Archived configs load as `relu`, and an unknown name is rejected. Initial weight bounds match Kaiming (0.1531 at fan-in 256) and Xavier-tanh (0.1804).
  - **Comparison** on the full train/val splits (no test data): `[32, 32]`, no dropout, AdamW lr 1e-3, weight decay 1e-4, batch 256, 30 epochs, `best_val_loss`, T = 1, seeds 42/43. Run: `results/runs/2026-11-28T15-03-05-292590_t08h_compare/` (`summary.json`, script copy).

    | Formulation | Activation | Val BCE (s42 / s43) | `pauc_recall` | `tnr_at_recall` | MCC |
    | --- | --- | --- | --- | --- | --- |
    | normalized | relu | 0.3262 / 0.3210 | 0.517 / 0.546 | 0.587 / 0.614 | 0.706 / 0.716 |
    | normalized | silu | 0.3433 / 0.3505 | 0.499 / 0.504 | 0.565 / 0.567 | 0.690 / 0.677 |
    | boundary | relu | 0.2037 / 0.2026 | 0.822 / 0.806 | 0.934 / 0.941 | 0.950 / 0.951 |
    | boundary | silu | 0.2066 / 0.2053 | 0.808 / 0.816 | 0.914 / 0.920 | 0.936 / 0.941 |

  - **Interpretation:** at this budget ReLU is better on every metric except one boundary pAUC (seed 43). The smoothness hypothesis is not supported here. All runs are undertrained, not overfit: training and validation BCE are almost equal, and the selected epoch is 26-30 of 30. SiLU may converge more slowly at a constant learning rate, so this is not a verdict at convergence. Keep both in the search and repeat the comparison after T08G. Boundary BCE includes the fixed-T term, so its loss is not directly comparable with the normalized one; the metric gap is large anyway.

### T08I - Stop unpromising tuning trials early

- [ ] **TODO** | Dependencies: T08B and T08D. Mainly for GP, whose trials are expensive; optional for NN.
- **Current state.** The tuner (`src/debbirth/tuning.py`) uses HyperOpt (TPE) with no Ray trial scheduler. Each trial trains to its full budget and calls `tune.report` once, at the end. HyperOpt only chooses the next configuration from finished trials. The historical GP tuner (`calibrate.py`, commit `21f2046`) imported `ASHAScheduler` but passed `scheduler=None` and also reported once, so trial pruning was never active.
- **Work.**
  - Report the validation objective at intermediate steps: GP generations through the T08D generation hook, and NN epochs. Pruning compares trials on these values.
  - Add an optional scheduler to `run_search`, off by default. ASHA is the obvious candidate; median stopping is an alternative. Record the scheduler and its settings in `search.json`.
  - Mark pruned trials in `trials.csv` and keep their saved runs, so they are not mistaken for failed or completed trials. `best.json` must select only from completed trials.
- **Comparability.** ASHA compares trials at the same step count, which penalizes configurations that start slowly but finish well. For GP this means large populations and strong parsimony. For NN it means cosine schedules, low learning rates and long warmup. Set the grace period with this in mind and state it in the protocol. Pruning must not use test data.
- **Scope.** Pruning saves compute across trials; it is not early stopping within a run. Final-program selection (GP last generation) and NN checkpoint selection are unchanged.
- **Done when:** small GP and NN searches with pruning enabled save intermediate reports, stop some trials, and keep pruned trials identifiable. A search with pruning off reproduces the current behavior. Measure the compute saved on a pilot GP search and record it.

### T09 - Train, tune, and compare the models

- [ ] **TODO** | Dependencies: T08, T08B, T06A, T06B, and T06C; T08A's CLI (`python -m src.debbirth.train`) is available for command-line execution.
- Before final training/tuning, confirm T06B and T06C are complete and inspect resolved configs for the revised GP set, feature schema, and disabled class weighting. Earlier pilot runs do not satisfy this prerequisite.
- Run the agreed experiments in distinct run directories. Record configurations, seeds, timing, model size/expression complexity, training history, and selected artifacts. Keep interrupted or failed runs identifiable.
- Freeze model choices using validation results, then evaluate the test split. Produce a consolidated table with macro-F1, MCC, per-class precision/recall, confusion counts, AUROC/AP, and probability quality where relevant.
- Plot learned boundary slices and `F`/`Psi` across the three maintenance regimes using the existing data and analytical constraints. Report agreement with the practical labels, including failures/timeouts, and identify extrapolation. A separate numerical critical-surface reference is not required.
- Broad-coverage versus near-boundary summaries may be useful diagnostics if results warrant them; do not generate extra evaluation datasets by default. AmP-specific performance belongs to T12.
- Measure both single-sample and batch inference cost under a recorded hardware/timing protocol. Include preprocessing and boundary comparison in the end-to-end surrogate timing.
- **Done when:** a reproducible comparison notebook/report links selected runs, tables, plots, uncertainty across seeds, and limitations. Performance conclusions must follow the results rather than the expected GP advantage.

### T10 - Measure sample efficiency and targeted ablations

- [ ] **TODO** | Dependencies: T09.
- Use nested stratified subsets of the training split, shared across models and seeds. Initial candidate fractions are 1%, 5%, 10%, 25%, 50%, and 100%; adjust after checking class counts and runtime, and record the final choice.
- Keep validation/test membership fixed. State whether hyperparameters remain fixed from T09 or are retuned with matched budgets; these answer different questions. Do not use test learning curves to tune the models.
- Plot performance versus training rows with variation across seeds. Use a small number of controlled ablations to investigate log preprocessing, `x_b`, or the revised primitive set; do not confound backend, formulation, and preprocessing changes when attributing gains.
- **Done when:** learning curves and an interpretation distinguish sample-efficiency evidence from preprocessing/tuning effects, with linked run identities.

### T11 - Extend simulation generation only where justified

- [ ] **DEFERRED** | Dependencies: T02/T09 identify a concrete sampling gap, or T12 establishes a need.
- **Decision (2026-09-06):** T02 supports reuse of the existing 199,989 rows for initial classification experiments. Revisit only for a demonstrated sampling need. Do not regenerate merely to remove f as an independent input or retry failures solely to recover theoretical feasibility.
- If transformed existing data are sufficient, mark this task `DEFERRED` with that finding. Revisit if boundary diagnostics or AmP coverage expose gaps.
- Otherwise, adapt a generator to sample normalized `(gamma, k, nu_b)`, passing `(g=gamma, k, v_Hb=nu_b, f=1)` to the existing solver for compatibility. Specify ranges and boundary-focused sampling from the measured gaps.
- Keep new datasets separate and save solver version/settings, timeout, sampling seed, and diagnostic/label policy. Retain timeouts/nonconvergence as negative practical-feasibility labels and keep their diagnostics separate from returned-solution constraint violations.
- **Done when:** either the no-new-data decision is recorded, or a small pilot confirms the new generator and its provenance before the needed dataset is produced. If new data change the benchmark, version the protocol and repeat affected comparisons explicitly.

### T12 - Explore AmP species relative to the learned boundary

- [ ] **TODO** | Dependencies: T09; access to suitable AmP data.
- Identify a versioned AmP source and retain species identity/model type. Check applicability of the standard embryo equations. Separate fitted species parameter sets from the repository's perturbed-parameter simulation dataset.
- Evaluate the learned classifier on AmP as a later application study. Expect strong feasibility skew and report false rejections/feasible-case recall appropriately; do not mistake performance on mostly feasible species for evidence of discrimination on both sides of the boundary. Do not redesign training around the AmP class proportions by default.
- Compute `eta = v_Hb/g^3` and plot species in `(eta, k)` space. At explicitly stated maternal food levels, compute `gamma`, `nu_b`, and signed margin `F(gamma,k) - log(nu_b)`.
- Find food-boundary intersections using `log(eta) + 3*log(gamma) = F(gamma,k)`, then `f_crit = g/gamma_crit`. Search an explicit admissible food interval, handle absent/multiple roots, and verify which side is feasible before calling a root the minimum viable food level.
- Plot margin and food thresholds with species metadata where available. Flag out-of-domain species and uncertain boundary estimates. Numerical comparisons are optional tools for a specific interpretation question, not required recovery of timeout-labeled points.
- **Done when:** a reproducible analysis links species provenance, derived values, plots, root-handling decisions, and supported ecological observations without turning associations into causal claims.

### T13 - Consolidate the research outputs

- [ ] **TODO** | Dependencies: completed relevant modeling/analysis milestones.
- Update `README.md` with working commands, the new formulations, selected artifacts, and result locations. Keep the accepted PDF unchanged and document methodological corrections separately.
- Summarize which hypotheses were supported, which were not, remaining solver/coverage limitations, and the strongest findings for the next paper. Keep historical and new results distinguishable.
- Before presenting the full critical-boundary characterization as proven, require T07's analytical completion; otherwise state the unresolved mathematical claim explicitly.
- Make this backlog reflect the actual remaining work; add follow-up tasks only when results or the user justify them.
- **Done when:** another session can reproduce the selected analyses using the recorded environment, data, configurations, and commands, and can identify the next unfinished research step.

### T14 - Audit labels and coverage against the analytical bounds

- [x] **DONE (2026-11-28)** | Dependencies: T02 audit outputs, T07 bounds. Informs T15 and T08; does not require new simulations.
- **Result** (`docs/analytical_bounds_audit.md`):
  - **Proven bounds:** no contradictions; they decide 54% of rows.
  - **Conjecture:** not contradicted by any valid solution.
  - **Band width:** up to about 11 decades for k > 1 at small gamma (this matters for T15).
  - **Coverage:** every half-decade cell has training rows near the practical boundary. The thinnest cells are at gamma near 1e3.
  - **Failures:** they are correct infeasible outcomes except in two corners, k > 7 with gamma < 0.1, and k <= 1 with gamma < 0.1. In those corners a bracketed solve finds that many are feasible: an estimated 2,300–5,300 rows at k <= 1, plus at least 343 below `k^-3` at k > 7.
  - **Open decision:** whether to keep, relabel or regenerate the labels in those corners is the user's call.
- For every split row, classify the position relative to the proven band:
  - **certainly infeasible:** `k nu_b >= 1`;
  - **certainly feasible:** `nu_b` below the lower bound, i.e. `nu_b < 1` for `k <= 1`, or `nu_b < lambda_low^3` for `k > 1`;
  - **inside the band.**
- Count label contradictions by solver diagnostic (success, timeout, error):
  - A feasible label in the certainly infeasible region would be a genuine label or schema error.
  - An infeasible label in the certainly feasible region shows where the practical label policy (timeouts as infeasible) departs from the mathematics. Check whether these concentrate near the boundary, which would indicate get_lb2 instability there.
- Report the fraction of rows the model-free rules would resolve, and the band width over `(gamma, k)`.
- **Coverage check:** the generator `parallel_gen_birth_pred_lhs_bound_v_Hb.m` samples `v_Hb` from `[f^3/k^3, f^3/k]` for `k > 1`, expanded by one decade (`ddec_1`).
  - The lower edge `f^3/k^3` is the proven limit of the critical maturity as `g -> inf` (Corollary 4 in `docs/birth_equations.md`). It is not proven to be a lower bound at every `g`; that is conjectured.
  - Check with the observed labels that the sampled band brackets the boundary across `(gamma, k)`, including the extreme-`gamma` corners where T02 found sparse coverage.
  - An earlier scratch estimate during T07 suggested the critical maturity fell below `f^3/k^3` at small `gamma`. It was a quadrature-resolution artifact: a refined grid gives `Psi -> 1/k` as `gamma -> 0`. It is retracted.
- **Test of the conjectured `f^3/k^3` bound:** the conjecture is `Psi > k^-3` for every gamma when `k > 1`, i.e. `v_Hb < f^3/k^3` implies feasible.
  - For `k > 1`, count rows with `nu_b < k^-3` (equivalently `v_Hb < f^3/k^3`), separately for the intermediate band `lambda_low^3 <= nu_b < k^-3`, where only the conjecture applies.
  - Report how many of these rows are labelled infeasible, split by solver diagnostic (success, timeout, error), and where they lie in `(gamma, k)`.
  - A *successful* get_lb2 run labelled infeasible below `f^3/k^3` would be a candidate counterexample. Inspect it before drawing conclusions. Timeout or error rows there reflect the practical label policy, not the mathematics.
  - Record whether the data support using `L = -3 log k` (k > 1) as an option in T15, and the `(gamma, k, f)` range the evidence covers. Evidence from labels does not prove the conjecture; keep it labelled as conjectured in `docs/birth_equations.md`.
- **Done when:** a short report in `docs/` with counts, plots and a script under `experiments/` records contradictions by diagnostic and the corner coverage, and states consequences for T15, the label policy and any future sampling (T11).

### T15 - Develop the bounded boundary formulation

- [ ] **TODO** | Dependencies: T07 (bounds), T05/T06 (boundary NN/GP), T06A (predictor). Coordinate with T08 so the variant enters the protocol before T09.
- **Idea:** build the proven bounds (P15) in `docs/birth_equations.md` into the boundary model. Learn an unrestricted `G(gamma, k[, x_b])` and set `F = L + (U - L) * sigmoid(G)`, with:
  - `U = -log k`;
  - `L = 0` for `k <= 1` and `L = 3 log(x_b / (k - 1 + x_b))` for `k > 1`.
  - Since 2026-11-29, a tighter proven `L` is available for `k > 1`: `max(3 log lambda_low, -3 log k)`, plus `log R(lambda_plus) - log k` inside the max when `gamma < 2/3` (Theorem 3, Proposition 6). `-3 log k` is no longer only an ablation. Which `L` to use is a T15 design choice.

  This enforces `F(gamma, 1) = 0`, `sign(F) = sign(1 - k)` and both bounds by construction. Classification stays `sigmoid((F - log nu_b)/T)` with the strict `F - log nu_b > 0` decision.
- **Implementation:**
  - Add it as an explicit boundary variant (for example `boundary_bounded`, or a boundary option recorded in the config). Keep the unconstrained boundary model unchanged as the reference.
  - Compute L and U centrally in `formulations.py` from `(gamma, k)` in a numerically stable log form, valid for all k > 0 including k = 1. The learner sees only G; maturity still enters only through the fixed offset.
  - NN: the final output is G and the bound map is applied outside the network. GP: evolve G and apply the map in the boundary fitness and in `GPBoundaryModel`.
  - Saved artifacts, `expression.txt` and the predictor must report F, Psi and the original-variable rule, not only G.
- **Considerations:**
  - The sigmoid saturates near the bounds, so check gradients and GP fitness where the band is wide (`k >> 1`, small `x_b`).
  - Practical labels may conflict with the lower bound wherever get_lb2 times out on analytically feasible points. Run T14 first or alongside, and compare against the unconstrained boundary model rather than replacing it.
- **Optional:** for `k > 1`, an alternative parametrization learns the critical birth length `lambda_R in (lambda_low, 1)` and sets `Psi = lambda_R^2 (x_b + lambda_R (1 - x_b)) / k`. Consider it only if the bounded F variant motivates it.
- **Done when:** NN and GP bounded variants train, save, reload and predict through the existing workflows. A small run confirms the bounds hold on extreme inputs, `F(gamma, 1) = 0`, decisions are strict and probability decreases with maturity. The variant is included in the T08 protocol as an explicit comparison or ablation.

### T16 - Robust birth solver and feasibility check (split into T16A and T16B)

Split on 2026-11-28 at the user's request. T16A produces the solver and the new labels for this project and is a priority before T09. T16B contributes the solver to DEBtool and can come later.

- **Evidence so far:**
  - **f dependence (proven, `docs/birth_equations.md`, elimination of the maternal food level).** Feasibility depends on f only through the normalized `gamma = g/f` and `nu_b = v_Hb/f^3`. The birth problem therefore has two parameters `(gamma, k)` plus `nu_b`, and the ODEs simplify accordingly. Birth is not independent of f in the original variables.
  - **get_lb instability (user observation).** get_lb (Newton-Raphson) breaks down in a band of points. The `*_get_lb*.csv` grid files in `data/raw/` (including a `tol1em10` variant) are the evidence; it is not yet documented in the repository. Document it here.
  - **get_lb2 failures (T14).** get_lb2 (shooting plus unbracketed fzero) breaks down in two corners of the LHS data, both with `gamma < 0.1`: `k > 7`, and `k <= 1`. At `k <= 1`, an estimated 2,300–5,300 failures are feasible.
    - Its residual has a pole at `lb = 0`, and fzero can stop there with exit flag -5.
    - get_lb2 returns fzero's exit flag as `info`; our generator treats any nonzero value as success.
    - Degenerate roots and nonconvergence are the same failure.
    - Tighter ODE tolerances do not help.
    - Bracketing fzero with the (P6) interval `f nu_b^(1/3) < lb < f (k nu_b)^(1/3)` (for k > 1) recovered a converged feasible root for all 16 sampled failures and reproduced the 6 controls. That is a small sample, not a validation.
  - **Analytical bounds.** The proven rules decide 54% of the LHS rows without any ODE solve: infeasible if `k v_Hb >= f^3`; feasible below the lower bound. Since 2026-11-29 (Theorem 3), `v_Hb < (f/k)^3` for k > 1 is also a proven feasibility rule; it decides region B, about 4% more. For gamma < 2/3, `Psi > R(lambda_plus)/k` (Proposition 6) decides further rows.

### T16A - Bracketed solver, validation and relabelling

- [ ] **TODO (priority: before T09)** | Dependencies: T07 (proofs), T14, T17.
- **Goal:** label the existing 199,989 split rows by mathematical feasibility with a (P6)-bracketed solver, and validate the solver in the same run. The sampled inputs and the splits do not change; only the labels are recomputed.
- **Solver.**
  - Start from `experiments/bracketed_birth_check.m`: get_lb2's residual, fzero bracketed by (P6) for lambda_b <= 1, and the birth rule applied to the root.
  - Apply the proven rules first and solve only inside the band.
  - Return an explicit status: feasible, infeasible (growth-limited, no root up to lambda_b = 1), or solver failure.
  - Record the fzero exit flag, the root, the residual and the runtime per row. Run in parallel and resumably, like `check_feasible_exitflags.m`.
- **One run on all rows both relabels and validates:**
  - **Agreement.** Where get_lb2 gave a valid solution (`solved_valid`), the new `lb` and label must match the stored ones. Report disagreements.
  - **Failures.** Report how the old failure classes (nonconvergence, degenerate root, timeout) resolve, by region and `(gamma, k)`, including both corners found in T14.
  - **Spurious growth-limited rows.** Also report how the 1,412 rows "solved" at or beyond the finite-egg limit `lambda_max` resolve (845 in the band; T14 follow-up). The old `solved_valid` class with `lambda_b >= 1` is not verified, so agreement checks apply only to `lambda_b < 1` rows.
  - **Proven bounds.** Labels must agree with them everywhere.
  - **Runtime.** Report it, including the worst cases.
- **Extra check near the boundary.** Re-solve a subset close to the new boundary (smallest margin between the root and the viability condition) with tighter ODE tolerances. Report label flips; they measure how far the ODE tolerance limits label accuracy.
- **Outputs.**
  - **Column layout (user decision, 2026-11-28).** `reached_birth` becomes the feasibility label under the `AGENTS.md` policy. The current get_lb2 labels move to a new column, `reached_birth_get_lb2_controlo26`, unchanged. Add a `birth_status` column (decided feasible, decided infeasible, undecided) and the solver diagnostics.
  - **Files.** Write the columns into the processed split CSVs and `deb_reach_birth.csv`, keeping rows and splits identical, and leave the raw CSVs untouched. Record the label-set version and source hashes. The preprocessing notebook regenerates `reached_birth` from raw get_lb2 output, so it must not be rerun without updating it.
  - **Loader.** It selects the target column explicitly, defaulting to `reached_birth`. CONTROLO'26 reproductions and archived-model evaluations must request `reached_birth_get_lb2_controlo26`. Check the notebooks and scripts that compare against the paper.
- **Policy.** Training on the new labels changes the target from "get_lb2 succeeds within its budget" to mathematical feasibility.
  - The user approved the policy on 2026-11-28 and it is in `AGENTS.md`: decided points get their mathematical label, from whichever method decides them; undecided points stay infeasible, with an explicit status. Update `docs/formulations_and_data.md` when the new label set and loader option exist.
  - Rerun T08 tuning results on the new labels before T09.
  - Rerun the T14 coverage check on the new labels.
- **Done when:** the new labels exist with their diagnostics, a validation report in `docs/` covers agreement, how the failures resolve, near-boundary tolerance sensitivity and runtime, and the loader can select the label set.

### T16B - DEBtool issue and pull request

- [ ] **TODO** | Dependencies: T16A. Not a blocker for T09.
- **Scope:**
  - **Functions.** Turn the T16A solver into DEBtool-style functions in normalized variables: a feasibility check (proven rules first, explicit status) and a bracketed length at birth.
  - **Optional.** A direct `Psi(gamma, k)`: `Phi(1)` for k <= 1, `Phi(lambda_R)` for k > 1. This needs care with quadrature accuracy; an earlier scratch estimate was wrong for that reason.
  - **Validation.** Also compare against get_lb on the `*_get_lb*.csv` grid files, and document the get_lb band.
  - **Upstream.** Read DEBtool's contribution conventions. Open an issue describing the get_lb2 exit-flag passthrough and the pole at `lb = 0`, with a minimal example, then a PR. Opening either is an outward action and needs the user's explicit go-ahead.
  - **Our generator.** It already checks `info > 0` and the (P6) bracket for `lambda_b < 1` (T17). It still accepts unverified roots with `lambda_b >= 1`, including spurious ones at `lambda_max`, so switch it to the new solver for any future data (T11).
- **Done when:** the functions exist on a DEBtool branch with DEBtool-style help text, and the issue and PR are opened with the user's approval, with their links recorded here.

### T17 - Check get_lb2 exit flags on feasible labels and fix the generator

- [x] **DONE (2026-11-28)** | Dependencies: T14 MATLAB recheck. Small; independent of T16.
- **Result:** there are no false feasible labels, and no relabelling is needed.
  - 84,491 of the 84,544 feasible labels reproduced with exit flag 1.
  - The other 53 (small k and g) failed in today's environment. For each of them, the stored `lb` was verified as a genuine root by a residual sign change within ±1e-4, matching to 1e-9.
  - This shows the practical target depends on the environment in that corner (see T16).
  - Details are in `docs/analytical_bounds_audit.md`.
- **Status (2026-11-28):**
  - **Generator fixed.** It accepts `lb` only if `info > 0` and, for `lb < f`, `lb` lies inside the (P6) bracket (relative tolerance 1e-2). Failures are recorded as `lb_solver_failure` or `lb_outside_p6_bracket`, with new `lb_exitflag` and `lb_in_p6_bracket` columns. Timeouts and execution errors now store NaN instead of 0.
  - **Check script ready.** `experiments/check_feasible_exitflags.m` is resumable, runs per-row timeouts on a parallel pool, and calls the shared `experiments/get_lb2_diag.m`. The user runs it; results go to `results/runs/t17_feasible_exitflags/exitflags.csv`. A 60-row smoke run reproduced the stored `lb` to about 1e-12 with exit flag 1.
  - **Remaining:** analyse the full run with the user and decide the policy.
- **Problem.** `get_lb2` returns fzero's exit flag as `info`, and `parallel_gen_birth_pred_lhs_bound_v_Hb.m` treats any nonzero `info` as success (`if ~info`). fzero flags -3 to -6 mean it stopped without a confirmed root.
  - Failures that end in an infeasible label (degenerate roots at `lb ~ 0`) are harmless under the practical policy.
  - A non-root stopping point inside `(0, 1)` that satisfies both birth conditions would give a **false feasible label**. The (P6) bracket cannot detect this: every feasible label already lies inside it, and the bracket is necessary but not sufficient.
- **Check.**
  - Rerun DEBtool `get_lb2` with exit-flag reporting (the `dflt` variant of `experiments/get_lb2_recheck.m`) on all 84,544 feasible-labelled rows. Use a parallel pool; at about 0.1 s per row this is roughly an hour.
  - Record the exit flag, residual and `lb` per row, and whether the rerun reproduces the stored `lb`.
  - Report feasible labels with exit flag <= 0, by region and `(gamma, k)`.
  - Do not change labels in this task. If any are found, decide the policy with the user (for example, relabel as solver failures, which are infeasible under the practical policy) and record it.
- **Generator fix.**
  - Require `info > 0`, store the fzero exit flag in its own column, and check the (P6) bracket on `lb`. Record failures with an explicit error type instead of `none`.
  - Keep the solver call itself unchanged, so the practical target stays the same apart from the bug fix. Replacing the solver is T16.
- **Reproducibility.** The dataset's MATLAB and DEBtool versions were not recorded. Record the versions used for the rerun, and report how often it reproduces the stored `lb` and labels.
- **Done when:** a short addition to `docs/analytical_bounds_audit.md` reports the exit-flag counts for feasible labels, together with any policy decision. The generator records exit flags and rejects non-positive ones.

## Progress and decisions

- **2026-11-29:** Completed the proof of `Psi > k^-3` for every gamma and k > 1 (Theorem 3, `docs/birth_equations.md`).
  - **Lemma 9 (analytical):** for gamma <= 0.05 near k = 1, keeping `I(eps)` gives freshness `j < (74/9) gamma^2 + e^(-3/(2 gamma))`, below the threshold of about `0.6 gamma`.
  - **Proposition 8 (computer-assisted):** covers `0.05 <= gamma <= 2.75` with a 2-D cell verification in `(gamma, lambda_k)`.
    - It keeps the exact trajectory formula, including I, and every factor is monotone on a cell.
    - Riemann sums and Abel summation give lower bounds on `1 - j`; (P26) gives `Delta` in closed form.
    - `experiments/checks/psi_k3_cells.py` passes 1,412 cells and skips 1,087 covered by Proposition 6, with worst margin 2.2e-4, in about 3 s.
    - A sanity check found the bounds below direct quadrature by about 1e-3, and reproducing `Delta` exactly. An artificially tightened margin fails, so the check is not vacuous.
  - **Consequences:**
    - `v_Hb < (f/k)^3` is a proven feasibility rule for k > 1. All 7,805 region-B rows are decided feasible, and their 343 infeasible labels are wrong by proof (for T16A).
    - T15 may use `L = -3 log k`.
    - `docs/analytical_bounds_audit.md` has a dated update note; its body is unchanged.
- **2026-11-29:** Proved Proposition 7 (`docs/birth_equations.md`, (P24)): `Psi > k^-3` for `gamma >= 2.75` and every k > 1.
  - **Proof:** two analytical steps, uniform in k: `Delta < 1 - x_b^(3/2)`, and `1 - j >= A(gamma)`, a one-variable integral. The final step, `A(gamma) > 1 - x_b^(3/2)` on [2.75, 32], is a finite computer-assisted verification. Both sides decrease in gamma, and right-endpoint Riemann sums give guaranteed lower bounds.
  - **Verification script:** `experiments/checks/psi_k3_bound.py` passes on 1,229 cells, with worst margin 9.1e-4 at gamma = 2.75.
  - **Coverage of region B (scratch):** Propositions 5-7 now cover 6,374 of 7,805 rows. The 1,431 uncovered rows (644 at gamma < 2/3 near k = 1, 787 at 2/3 <= gamma < 2.75) are all labelled feasible, so no label in region B depends on the open part.
  - **Still open:** `2/3 <= gamma < 2.75` for all k > 1, and `gamma < 2/3` with `1 < k < k_S`. Reaching k -> 1 needs the I(epsilon) term in Eq. (18).
- **2026-11-29:** Proved Lemma 8 and Proposition 6 (`docs/birth_equations.md`, (P21)-(P23)), and explained the freshness `j` of Lemma 7. Documentation only; no labels changed.
  - **Lemma 8:** any egg whose maturation source S is still rising at birth (`Q >= 0`, Lemma 4) is viable, for every k.
  - **Proposition 6:** for `gamma < 2/3` and k > 1, `Psi > R(lambda_plus)/k` with explicit `lambda_plus(gamma)`. Hence `k Psi -> 1` as `gamma -> 0`, and `Psi > k^-3` for `k >= k_S(gamma)` (1.17 at gamma = 0.1).
  - **Still open:** `Psi > k^-3` for `gamma < 2/3` with `1 < k < k_S`, and for `2/3 <= gamma < 32`.
  - **Effect on the processed data (scratch check):**
    - All 343 region-B infeasible labels (the k > 5.4, gamma < 0.1 corner) are now below a proven bound, so they are wrong by proof. Propositions 5 and 6 cover 6,106 of the 7,805 region-B rows.
    - The new bound `Psi > R(lambda_plus)/k` decides 11,477 further k > 1 rows. Of these, 1,290 are labelled infeasible: 747 nonconvergence, 541 degenerate roots, and 2 converged get_lb2 solves.
    - The 2 converged rows are train rows 102240 and 151536, with gamma ≈ 0.0105, k ≈ 5.7 and `nu_b` within 0.02% and 0.8% of the bound. Their roots satisfy `lambda_b < lambda_plus`, and quadrature gives `D ≈ 3e-6` and `8e-6 > 0`, so they are feasible.
  - **T16A and T15:** T16A should apply (P23) as a proven rule and record these corrections in the new label set. T15 can use `L = max(3 log lambda_low, log R(lambda_plus) - log k)` for gamma < 2/3.
- **2026-11-29:** Partially proved the conjectured bound `Psi > k^-3` for k > 1 (`docs/birth_equations.md`, after Corollary 4). Documentation only.
  - **Lemma 7:** `Psi > k^-3` holds exactly when `Phi(lambda_k) < k^-3`, where `R(lambda_k) = k^-2`. It is a statement about one explicit trajectory, and via (P17) it says that maintenance erases enough of the growth memory.
  - **Proposition 5:** the bound holds for `gamma >= 32` (`g >= 32 f`) and every k > 1. The margin is about `ln(gamma)/gamma` against `3/(2 gamma)`.
  - **Still open:** `gamma < 32`. Two routes: the first-order condition at k = 1, `j_1(gamma) < 2 gamma/(2 gamma + 3)`, and monotonicity of `k^3 Psi` in k.
  - **Checks:** a throwaway quadrature, not part of the proof, confirmed the intermediate bounds and found the bound positive on `gamma` in [1e-3, 1e4], k in [1.001, 100].
  - **Rows affected:** the 343 corner failures below `k^-3` (gamma < 0.1) are not covered by the proven range.
- **2026-11-28:** Completed T08G: per-batch cosine/constant learning-rate schedule with warmup, floor and gradient clipping; defaults reproduce earlier training exactly. In a matched 60-epoch comparison cosine at 3e-3 was best for both formulations; normalized is still undertrained at 60 epochs. The epoch budget stays a T08 protocol decision rather than a search dimension.
- **2026-11-28:** Label columns and get_lb2 failure modes.
  - **Columns (user decision).** `reached_birth` will hold the feasibility label under the new policy; the get_lb2 labels move to `reached_birth_get_lb2_controlo26` (T16A). The `AGENTS.md` policy also now defines verified infeasibility as no sign change on the (P6) bracket.
  - **Failure modes from the equations doc.** Both corners are numerical, because the feasible set in `nu_b` is `(0, Psi)` (Theorems 1 and 2).
    - The pole at `lb = 0` explains the k > 7 corner.
    - The finite-egg limit `lambda_max(gamma)` (Lemma 1; about 4 at small gamma) explains the k <= 1, small-gamma corner. get_lb2's start `nu_b^(1/3) > 1` walks into that singularity; an fzero trace on 33 failures confirmed it.
    - 1,412 "solved" growth-limited rows sit at or beyond `lambda_max` and are not solutions.
- **2026-11-28:** Split T16 at the user's request. T16A (bracketed solver, validation and relabelling of the existing rows) is a priority before T09; T16B (DEBtool issue and PR) comes later. One full run of the bracketed solver both relabels and validates against the converged get_lb2 rows.
- **2026-11-28:** Completed T14.
  - **Band width.** `audit_analytical_bounds.py` now adds the analytical band-width map. It is up to about 11 decades at k > 1, gamma = 1e-3.
  - **Failure neighbourhoods.** Each failure is classified by its 10 nearest valid solutions. Failures are infeasible-side except in two corners, k > 7 and k <= 1, both with gamma < 0.1.
    - At k <= 1, gamma >= 0.1, a bracketed solve (`bracketed_birth_check.m`, sample from `sample_band_failures.py`) confirmed all 41 sampled failures as growth-limited and infeasible.
    - At k <= 1, gamma < 0.1, it found 48 of 75 sampled failures feasible, an estimated 2,300–5,300 rows overall.
  - **Coverage.** No empty cells; 8 cells have fewer than 20 near-boundary rows, all at log10 gamma > 2.5.
  - **Labels.** Unchanged; relabelling the corners is the user's decision.
- **2026-11-28:** Completed T17. The user ran `check_feasible_exitflags.m` on all 84,544 feasible labels.
  - **Reproduced:** 84,491 rows, with exit flag 1.
  - **Not reproduced:** 53 rows with `k <= 0.036` and `g <= 0.026`. Today's MATLAB/DEBtool fails on them (flags -3/-5, a spurious root with `lb > 1`, or a timeout).
  - **Verification:** `verify_stored_lb.m` confirmed every stored `lb` of those 53 as a genuine root.
  - **Outcome:** no false feasible labels, and no relabelling. Regenerating in today's environment would turn those 53 negative, so the dataset's practical target is not fully reproducible without the original versions.
- **2026-11-28:** Started T17.
  - **Generator.** `parallel_gen_birth_pred_lhs_bound_v_Hb.m` now accepts a length at birth only with a positive fzero exit flag and inside the (P6) bracket. It records the exit flag and bracket check in their own columns, and explicit failure types, and stores NaN instead of 0 for unsolved timeouts. A direct test on a degenerate root, a nonconvergence row, valid feasible rows, a growth-limited row and `k = 1` gave the expected outcomes. The generator itself has not been rerun, and the supplied data are unchanged.
  - **Check script.** `experiments/check_feasible_exitflags.m` reruns get_lb2 on the 84,544 feasible labels; a smoke test passed. The user will run the full check.
- **2026-11-28:** Added T17 at the user's request, as a priority before T09. It checks get_lb2 exit flags on all feasible labels for possible false positives, and fixes the generator's `if ~info` acceptance of failed fzero runs.
- **2026-11-28:** Added T16 at the user's request: a robust birth solver and feasibility check for DEBtool, using the analytical bounds and a bracketed root search, to be proposed upstream as an issue and PR. Planning only; no code yet.
- **2026-11-28:** Started T14 with the conjecture test (`experiments/audit_analytical_bounds.py`, `docs/analytical_bounds_audit.md`).
  - **Contradictions:** no feasible label above `1/k`; no infeasible label below the proven lower bound.
  - **Conjecture:** none of the 14,920 valid get_lb2 infeasible solutions with k > 1 lies below `k^-3`. All 343 infeasible labels in the conjectured band are solver failures: 175 nonconvergence and 168 degenerate roots. They sit at k > 5.4 and gamma < 0.1, where failures are interleaved with feasible rows across the whole band. At large gamma, the labels bracket `k^-3` without resolving the sign of `Psi - k^-3`. The conjecture is not contradicted and stays unproven.
  - **Degenerate roots:** a new failure mode. 1,580 rows with `success=true` but `lb ~ 1e-15`, detected with the (P6) length bracket. Their negative labels are kept under the practical policy.
  - **T15:** keep the proven L as the default; `-3 log k` as an ablation.
  - **MATLAB recheck** (`experiments/get_lb2_recheck.m`; R2025a, DEBtool_M `dab109ba`). Run on 16 sampled corner failures from region B and 6 valid controls.
    - get_lb2 returns fzero's exit flag as `info`, and the generator treats any nonzero value as success. Degenerate roots are exit flag -5, fzero stopping at the residual's pole at `lb = 0`.
    - Degenerate roots and nonconvergence are the same failure; 4 of the 16 switched category on rerun.
    - Tighter ODE tolerances do not help.
    - fzero bracketed by the (P6) interval finds a converged feasible root for all 16 failures and reproduces all 6 controls.
    - Labels are unchanged. Whether to relabel or exclude these rows is for the user to decide. Future generation (T11) should check the exit flag and the (P6) bracket, or bracket the search.
- **2026-11-28:** Completed T08H: configurable NN activation with unchanged default training. In a 30-epoch matched comparison ReLU beat SiLU for both formulations, but all runs were still improving at the last epoch, so T08G should come before drawing a conclusion. Both stay in the search.
- **2026-11-28:** Discussed NN architecture improvements with the user. Added T08G (NN learning-rate schedule and epoch budget) and T08H (configurable activation, SiLU as a tuning choice against ReLU). Training temperature stays fixed per run and is searched, not learned. Ensembles are not being explored for now. Changed the example search spaces: NN dropout is now `choice([0, 0.05, 0.1, 0.2])` so no dropout is reachable, capacity extends to 4 layers and width 256, and boundary searches in both families add `boundary_temperature ~ loguniform(0.1, 2.0)`. A direct check confirmed the spaces pass the tuner's key checks and resolve to valid configs; no search was run.

- **2026-11-28:** Reorganized validation scripts at the user's request. The reusable smoke checks moved to `experiments/checks/` (`gp_training`, `nn_training`, `tuning_metrics`); all three pass there. `gp_training` gained the archived-GP inference check from `validate_t06a`. Removed the one-off `validate_t06a.py`, which depended on git-ignored run directories and no longer ran, and `validate_t06bc.py`. Earlier entries keep the old script names.
- **2026-11-28:** Discussed T08C with the user and recorded the findings in the task; no decision or code yet. Added T08F (GP population diversity measure) at the user's request. The user wants no ephemeral constants in GP; the shipped configs already use `const_range=None` with fixed named constants. GP algorithmic improvements, including a possible move to DEAP, are tracked as a Notion task.
- **2026-11-28:** Completed T08E: high-recall D/E metrics, frozen order-statistic thresholds and regional recall in `evaluate/operating_point.py`. Every run saves `metrics/operating_point.json`, and the tuner defaults to `pauc_recall`. Tiny GP/NN searches and direct definition checks passed. A tiny GP already showed a worst cell recall of 0.953 against a global 0.990.
- **2026-11-28:** Decided the tuning objective with the user. The models will be deployed in calibration and as an NN feasibility loss, so the objective must make false rejections rare, be reliable across the LHS domain, and not depend on prevalence; paper comparability is irrelevant. Recorded specificity at fixed recall (D), high-recall partial AUROC (E), an order-statistic rule for the frozen threshold, and regional diagnostics in `docs/tuning_metrics.md`. Added T08E to implement them. Planning and documentation only.
- **2026-10-04:** Completed T08B: `src/debbirth/tuning.py` with example scripts `experiments/tune_{gp,nn}.py` (Ray Tune 2.58 + HyperOpt 0.3, now in `requirements.txt`). Per the user: every trial is a saved run, the selected trial is the artifact (no retraining), and `calibrate.py` is removed. Tiny GP/NN searches completed; their selected trials reloaded and reproduced exactly through the CLI.
- **2026-10-03:** Added `--no-save` to the T08A CLI at the user's request: in-memory training and validation with printed progress and no directory or files. CLI and docs only; trainers unchanged.
- **2026-10-03:** Completed T08D: GP and NN trainers print and stream per-step validation (shared `val_bce` plus `BinaryMetrics`) to `progress.csv` during training. A gplearn generation hook leaves evolution unchanged (identical programs with logging on and off). T08D.1 (plot) remains TODO. Follow-up: shared `train_loss` column and an aligned table printout (banner, best markers, ETA, summary).
- **2026-10-03:** Added T08D at the user's request: print and save validation loss and metrics at every GP generation and NN epoch while runs train, using a shared format. A validation-curve plot is lower-priority subtask T08D.1. Clarified that gplearn reports raw (unpenalized) training loss and that parsimony acts only in tournaments. Planning only.

- **2026-10-03:** Expanded the derivation of the k > 1 lower bound (Lemma 6) and stated the bounds on F for all k as (P15) in `docs/birth_equations.md`. Added T15, the bounded boundary formulation `F = L + (U - L) sigmoid(G)` (user-approved idea), and T14, an audit of labels and sampling coverage against the analytical bounds.

  Proved Corollary 4: as `g/f -> inf`, `Psi -> min(1, k^-3)` and `lambda_R -> 1/k`, the asymptote seen in the paper's plots, and the lower bound `lambda_low^3` is asymptotically exact. Whether `Psi > k^-3` for every gamma remains a conjecture.

  The paper's Section II "sufficient but not necessary" wording is a typo for "necessary but not sufficient", per the user. The note about it was removed from the docs, and AGENTS.md now says not to flag it. Planning and documentation only.
- **2026-10-02:** Completed T07: proved Lemma C (`lambda_R` is the unique zero of D for k > 1), so `nu_b < Psi` is now proven in both directions for all k. Documentation only.
- **2026-10-02:** T07 partially completed in `docs/birth_equations.md`: feasibility definition, Lemmas 1-6, Theorems 1-2 and Corollary 3. The characterization `nu_b < Psi` is proven for k <= 1. For k > 1 it is proven sufficient; necessity is conditional on the open Lemma C, which is stated precisely. AGENTS.md records this status and the proven bounds on `log Psi`. Documentation only; no code or models changed.
- **2026-10-02:** Completed T08A: shared training CLI `python -m src.debbirth.train`, with `cli_invocation.json` records. Per the user: hyperparameters stay in configs, and a config's outdir is provenance (fresh run directory unless `--outdir`). Added NN `run_name` for parity with GP. Small GP/NN boundary runs reproduced exactly from their saved configs.
- **2026-10-02:** Completed T06A: shared `ParameterPredictor` with `NNPredictor`/`GPPredictor`, one-pass GP validation, and coordinate-aware plotting (normalized axes, critical curves/surfaces, verified slices). Run: `results/runs/2026-10-02T17-07-29-933074_t06a_validation/`.
- **2026-10-02:** Completed T06: production boundary GP engine (`boundary.py`), normalized/boundary training through `train_gp_classifier`, exact `expression.txt` with original-variable rules; validation run `results/runs/2026-10-02T16-55-47-145588_t06_gp_validation/`. Simplified exports stay with T06D.
- **2026-10-02:** Completed T06C (unweighted defaults; weighted configs kept as `*_balanced`/`*_pos_weight`) and T06B (revised function set and `gp_normalized`/`gp_boundary` configs with `x_b`) before T06, so T06 pilots use final settings. Decided that GP final-program selection stays at the last generation (generations are tuned); added T08C for alternative policies. Moved export-semantics agreement from T06B to the new T06D after reverting an out-of-scope `symbolic.py` change. Validation run: `results/runs/2026-10-02T16-16-03-355538_t06bc_validation/`.
- **2026-09-08:** Added T06B for the revised GP function set from `docs/next_steps.md` and T06C for unweighted classifier defaults at the user's request. Both are prerequisites for final protocol/results (T08/T09), with propagation into JSON-based tuning (T08B). Preserve historical weighted models/function sets for disclosed benchmarks. Planning-only update; no code, experiment configs, or models changed.

- **2026-09-08:** Completed T05 and the NN interfaces needed from T06A. Both variants train/save/reload through the existing NN workflow; selected checkpoint metrics and original-parameter inference were verified in `debbirth`, including exact fresh-process reload and historical NN predictions. See `docs/nn_formulations.md` and the T05 run summary. Preserved practical solver-failure labels, supplied data, archived artifacts and historical tuning; left GP integration, shared plotting, temperature/full tuning and the rest of T06A for subsequent tasks.

- **2026-09-06:** Repository orientation completed and `AGENTS.md` written. User specified conda `debbirth`, minimal test creation, priority for new formulations, and openness to a GP backend change if needed. Created this backlog. No environment verification, new model implementation, or training is claimed complete.
- **2026-09-06:** Added the requested structural improvements to T03/T05/T06/T08 and added T06A for shared inference/evaluation. Recorded source-inspection findings to address: ignored GP split settings, directory creation during config construction, NN inference mode/no-scaling handling, checkpoint selection, repeated prediction passes, and original-coordinate plotting assumptions. Added T08A as a proposed minimal training CLI. No refactor or CLI implementation has been performed.
- **2026-09-06:** Completed T01 and recorded commands/results in `docs/environment_baseline.md`. The conda environment and both archived model loaders work. Approved reads outside the sandbox confirmed the data are intact. Next: T02 normalization/coverage audit.
- **2026-09-06:** Completed T02 with the reproducible audit script, report, source hashes, row mapping, and plots. Normalization preserves 199,989 distinct rows without audited cross-split near-duplicate leakage. Retained all original labels and splits, documented solver-failure/timeout caveats, and deferred T11. Next: T03 shared formulation/data/config work.
- **2026-09-06:** User clarified that solver timeouts/nonconvergence are infeasible for the intended practical screening task. Retained that policy without alternative-solver relabeling. Kept AmP evaluation in T12 and extra distribution-specific evaluations optional. Replaced T07's numerical-reference project with lightweight analytical-contract/implementation work and removed it as a dependency for training/tuning.
- **2026-09-06:** User approved T07 as an explicit mathematical-proof review: assumptions, scaling/integrals, attainable-maturity interval, critical endpoint, lambda_R existence/selection and any necessary uniqueness, and strict boundary treatment. Completion requires analytical justification, not numerical verification. Initial model work can proceed independently, but a claim of a complete proof depends on T07. This chat is now planning-only.
- **2026-09-06:** Completed T03 using the user-selected `full_par` name, JSON experiment settings, and explicit rejection of validation-free training. Shared preparation preserves row identity and maturity offsets; configs no longer create directories and GP settings are reconstructable by named primitives. Direct checks and small GP/NN runs passed in `debbirth`; see `docs/formulations_and_data.md` and `results/runs/t03_validation/summary.json`. No new-model tuning, GP backend migration, solver work, or data relabeling was performed.
- **2026-09-07:** Replaced GP name/value JSON constants with registered names only. Old entries remain readable only when matching the registry; new saves always use names. Direct validation passed, with archived GP inference unchanged.
- **2026-09-07:** Added T08B for base-JSON plus sampled-override tuning integration and made it a dependency of T09. Reopened T03 narrowly for the best-model saving path/provenance regression found during tuning-code inspection. Preserved the completed shared-foundation results. This update changes the backlog only; neither the regression fix nor tuning integration has been implemented or run.
- **2026-09-08:** Completed the T03 regression correction: selected-model saving returns its resolved config/path and retains data provenance. Four save/test-evaluation combinations passed direct checks with a tiny real GP model; saved models reloaded with identical predictions. Ray/HyperOpt are absent, so search orchestration/results were simulated while executing the actual finalization function. No dependencies were installed, and no full search, source-data changes, or archived-artifact changes were made. T03 is DONE; T08B remains TODO.
- **2026-09-08:** Completed T04 with gplearn as the priority and selected backend for all formulations. A small normalized classifier and fixed-offset boundary prototype trained and reloaded successfully; boundary sample-mask, parallelism and alignment checks passed. `docs/gp_backend_decision.md` records the experiment, the private fitness/source dependency, final-selection/parsimony distinction, and the conditional benefits of DEAP/PySR. Production GP integration remains T06; no backend migration, data relabeling or test-set evaluation was performed.
- **2026-09-08:** User accepted the gplearn recommendation and requested a clearer boundary explanation. Expanded `docs/gp_backend_decision.md` with the representation/loss derivation and its mapping to the implemented fitness. Existing `full_par` artifacts/tuning remain reusable without a backend-driven rerun; comparisons must disclose historical protocol differences. Documentation-only follow-up; T04 remains DONE.
