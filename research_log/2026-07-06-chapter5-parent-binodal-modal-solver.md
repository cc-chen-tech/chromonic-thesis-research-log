# Chapter 5 Parent-Binodal Plus Modal-Stationarity Solver

## Question

The parent-binodal/modal residual scaffold puts length-fractionation residuals
and nematic modal stationarity into one vector. The next step is a solver that
can drive this combined vector, at least in a controlled exact limit.

## Implementation

Added:

```text
Chapter5ParentBinodalModalRoot
solve_chapter5_parent_binodal_modal_root(...)
```

The solver uses the same finite-difference Gauss-Newton/backtracking pattern
as the fixed-ODF parent-binodal solver, but with the full variable vector:

```text
log rho_l^I
log rho_l^N
phase-fraction logit
nematic modal coefficients
nematic beta lambda_1
```

The residual vector is:

```text
[mu_l^I - mu_l^N,
 Pi_I - Pi_N,
 lever_l,
 modal stationarity residuals,
 scalar lambda residual]
```

## Test

The first verification uses an exact isotropic limit:

```text
isotropic diagnostic = nematic modal diagnostic
rho_l^I = rho_l^N = parent rho_l
nematic modal coefficients = constant isotropic field plus zero higher modes
```

In this limit the combined residual is already at quadrature-level tolerance,
so the solver should report convergence without taking a step.

## Verification

```text
git diff --check -- src/chromonic/chapter5_residual.py tests/test_chapter5_residual.py
python3 -m py_compile src/chromonic/chapter5_residual.py tests/test_chapter5_residual.py
PYTHONPATH=src python3 -W error::RuntimeWarning -m pytest tests/test_chapter5_residual.py -k "modal_solver_converges"
PYTHONPATH=src python3 -W error::RuntimeWarning -m pytest tests/test_chapter5_residual.py -k "coexistence_residual or parent_binodal or phase_state_from_densities or log_state or fixed_odf or modal_residual_appends or modal_solver_converges or low_order_coexistence_root"
```

All passed.

## Boundary

This is the first combined solver, but only verified in a controlled exact
limit. It does not yet prove a nontrivial I-N binodal. The next step is to run
the same combined solver on the nontrivial branch where the fixed-ODF solver
collapsed toward the phase-fraction boundary, then record whether simultaneous
modal relaxation reduces the lever-rule and stationarity residuals or exposes
another missing physical term.
