# Chapter 5 Parent-Binodal Fixed-ODF Solver

## Question

The parent-binodal residual now has a solver-ready log-density/logit vector.
The next step is to verify that this vector can actually be driven to zero in
a controlled limit before using it for nontrivial I-N coexistence.

## Implementation

Added:

```text
Chapter5ParentBinodalFixedODFRoot
solve_chapter5_parent_binodal_fixed_odf_root(...)
```

The solver uses finite-difference Gauss-Newton with a simple damping/backtrack
step. Its variables are:

```text
log rho_l^I
log rho_l^N
phase-fraction logit eta
```

and its residual vector is the fixed-ODF parent-binodal vector:

```text
[mu_l^I - mu_l^N,
 Pi_I - Pi_N,
 rho_l^0 - (1 - v) rho_l^I - v rho_l^N]
```

## Tests

Two controlled checks were added:

1. Exact identical-phase limit: isotropic and nematic diagnostics are the same,
   both phase densities equal the parent, and the solver reports convergence
   without taking a step.
2. Density-offset identical-phase limit: both phases start at `1.03 * parent`;
   the solver reduces the residual to tolerance and returns both phase density
   vectors to the parent distribution.

These tests verify the solver mechanics and variable parameterization. They do
not claim a physical I-N binodal.

## Verification

```text
git diff --check -- src/chromonic/chapter5_residual.py tests/test_chapter5_residual.py
python3 -m py_compile src/chromonic/chapter5_residual.py tests/test_chapter5_residual.py
PYTHONPATH=src python3 -W error::RuntimeWarning -m pytest tests/test_chapter5_residual.py -k "fixed_odf_solver"
PYTHONPATH=src python3 -W error::RuntimeWarning -m pytest tests/test_chapter5_residual.py -k "coexistence_residual or parent_binodal or phase_state_from_densities or log_state or fixed_odf_solver or low_order_coexistence_root"
```

All passed.

## Boundary

This is the first actual root solver for the parent-binodal residual, but only
with fixed ODF diagnostics. A genuine Chapter 5 binodal still requires solving
the nematic modal ODF stationarity together with the length-fractionation
variables, then checking the full length-resolved chemical-potential residual,
pressure equality, lever rule, and cutoff stability on a nontrivial I-N pair.
