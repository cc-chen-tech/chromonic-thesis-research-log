# Chapter 5 Near-Critical Coexistence Residuals

## Question

The near-critical modal branch solves the single-phase nonlinear Chapter 5
equations. The next question is whether that branch can be inserted into the
I-N coexistence ledger:

```text
single-phase modal root
  -> F, mu_l, Pi phase-state ledger
  -> I-N residual diagnostics.
```

This is not a binodal solve. It is a controlled residual audit at fixed
aggregate density, designed to show what remains after the single-phase
`H(theta), beta lambda_1` closure is available.

## Implementation

Added:

```text
diagnose_chapter5_near_critical_coexistence_residuals(...)
```

For each near-critical modal root, the diagnostic:

1. builds the corresponding isotropic single-phase free-energy diagnostic;
2. builds the nematic modal free-energy diagnostic;
3. converts both to `Chapter5CoexistencePhaseState` at the same aggregate
   density;
4. evaluates `chapter5_in_coexistence_residual(...)`.

The total molecule density is chosen from the supplied `nematic_fraction`, so
the lever-rule/global molecule residual is zero by construction. The remaining
reported residuals are therefore the meaningful thermodynamic gaps:

```text
mu_l^N - mu_l^I
Pi_N - Pi_I
```

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_near_critical_coexistence_residuals.py
```

## Output

```text
chapter5_near_critical_coexistence_residuals
critical_d_rho=3.80780557159
aggregate_density=2
nematic_fraction=0.5
branch_converged=True
max_abs_modal_residual=2.31001884288e-11
max_chemical_potential_residual=4.97001485584e-05
max_abs_pressure_residual=3.5527136788e-15
max_abs_global_molecule_residual=0

reduced_distance  d_rho          p2                fractionation_ratio  free_energy_delta   max_mu_residual   pressure_residual    linear_mu_projection
0.002             3.81542118273  0.000491455567229 1.00000051282        2.52572762705e-06  4.1899930352e-05  -3.5527136788e-15  -3.49165894367e-06
0.005             3.82684459945  0.00135638355287  1.0000024738         7.96364503364e-06  4.20989152801e-05  1.7763568394e-15   -3.50824289382e-06
0.01              3.8458836273   0.0027368521295   1.00000938648        2.76339605549e-05  4.30455072831e-05 -1.7763568394e-15  -3.58712560001e-06
0.02              3.88396168302  0.0054611006896   1.00003654567        0.000108854376298  4.97001485584e-05  1.7763568394e-15   -4.14167865706e-06
```

## Interpretation

The single-phase modal branch now feeds the coexistence machinery cleanly:

- modal stationarity residual is below `2.4e-11`;
- pressure residual is zero to floating-point precision for this same-density
  audit;
- global molecule residual is zero by construction;
- the nematic branch has slightly longer aggregates than isotropic, with
  fractionation ratio increasing from `1.0000005` to `1.0000365`;
- the remaining gap is length-resolved chemical-potential equality, at
  `~4e-5`.

Therefore the bottleneck has moved:

```text
not: solve H(theta), beta lambda_1 for the nematic phase
now: choose phase densities / reservoir terms / cloud constraints so mu_l and Pi close simultaneously
```

This is the correct staging for a real binodal solve. It gives the I-N solver a
well-controlled near-critical single-phase backend and a small, explicit
residual target.

## Next Step

Use this residual diagnostic to start a cloud/binodal continuation:

```text
unknowns:
  rho_I, rho_N, phase fraction or cloud density,
  optional reservoir/solvent controls,
  nematic modal coefficients.

conditions:
  mu_l^I = mu_l^N,
  Pi_I = Pi_N,
  parent/cloud lever rule,
  nematic modal stationarity.
```

The present note is not claiming that the near-critical same-density pair is a
binodal. It only proves that the single-phase closure now supplies the correct
objects for the binodal calculation.
