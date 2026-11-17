# DEB birth dataset: data description

## How the predictions would be used

A birth classifier would screen candidate parameter sets, for example during parameter estimation, before the differential equations are solved. Its two kinds of mistakes have different consequences:

- **A feasible parameter set predicted as infeasible** is discarded. The equations are never solved for it, so nothing reveals the mistake. If such errors concentrate in some region of parameter space, that region becomes unreachable, even if the true parameters of the organism lie there.
- **An infeasible parameter set predicted as feasible** is passed on to the solver, which then fails or reports that birth is not reached. The mistake is detected, but the computation time is wasted.

## The dataset

Each row is a parameter set of the standard DEB model, labelled by whether an organism with these parameters reaches birth (`reached_birth`). The labels were obtained by numerically solving the model equations for each parameter set. Solving took about 0.1 s per parameter set (median), occasionally several seconds; runs that did not finish within the solver's time limit are labelled as not reaching birth.

The parameter sets were sampled to cover a broad range of model behaviour, so about 42% of the rows reach birth. Each parameter set was generated from the parameters of an Add-my-Pet (AmP) species, a collection of DEB parameter estimates for thousands of animal species (see `generator_species`). The rows are not exact parameter estimates for that species.

## Columns

- `generator_species`: The AmP species whose parameters were used to generate this parameter set.
- `point_id`: The identifier of the parameter set within its `generator_species`.
- `z`: The zoom factor $z$ (-)
- `v`: The energy conductance $\dot{v}$ (cm/d)
- `kap`: The allocation fraction to soma $\kappa$ (-)
- `E_G`: The specific cost for structure $[E_G]$ (J/cm³)
- `p_M`: The volume-specific somatic maintenance costs $[\dot{p}_M]$ (J/d.cm³)
- `E_Hb`: The maturity at birth $E_H^b$ (J)
- `k_J`: The maturity maintenance rate coefficient $\dot{k}_J$ (1/d)
- `f`: The scaled functional response $f$ (-)
- `reached_birth`: Whether the simulated organism reached birth (True/False). This is the response.
