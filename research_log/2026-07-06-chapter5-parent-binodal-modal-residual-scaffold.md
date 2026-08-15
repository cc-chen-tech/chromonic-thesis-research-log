# Chapter 5 Parent-Binodal Plus Modal-Stationarity Residual Scaffold

## Question

The fixed-ODF nontrivial attempt showed a clear boundary: length-resolved
chemical potentials can be matched, but the solve collapses toward the phase
fraction boundary and leaves a large ODF-stationarity residual. The next target
is a residual vector that includes nematic modal stationarity in the same
object as the parent-binodal equations.

## Implementation

Added:

```text
Chapter5ParentBinodalModalResidualVector
evaluate_chapter5_parent_binodal_modal_residual_from_log_state(...)
```

The evaluator takes:

```text
parent rho_l^0
fixed isotropic diagnostic
nematic modal coefficients
nematic beta lambda_1
log rho_l^I
log rho_l^N
phase-fraction logit
```

It then:

1. evaluates the Chapter 5 nematic modal residual,
2. reconstructs the nematic field from the modal coefficients,
3. recomputes the nematic free-energy diagnostic from that field,
4. evaluates the parent-binodal residual with that modal-derived nematic
   diagnostic, and
5. concatenates the residual blocks:

```text
[mu_l^I - mu_l^N,
 Pi_I - Pi_N,
 lever_l,
 modal stationarity residuals,
 scalar lambda residual]
```

## Test

The focused test checks that:

```text
combined vector prefix = parent-binodal vector
combined vector suffix = modal residual vector
max_abs_residual = max norm of the combined vector
perturbing a modal coefficient changes the modal block and nematic free energy
```

The last check matters because it verifies that the nematic phase diagnostic is
recomputed from the modal coefficients rather than treated as a fixed stored
state.

## Verification

```text
git diff --check -- src/chromonic/chapter5_residual.py tests/test_chapter5_residual.py
python3 -m py_compile src/chromonic/chapter5_residual.py tests/test_chapter5_residual.py
PYTHONPATH=src python3 -W error::RuntimeWarning -m pytest tests/test_chapter5_residual.py -k "modal_residual_appends"
PYTHONPATH=src python3 -W error::RuntimeWarning -m pytest tests/test_chapter5_residual.py -k "coexistence_residual or parent_binodal or phase_state_from_densities or log_state or fixed_odf or modal_residual_appends or low_order_coexistence_root"
```

All passed.

## Boundary

This is a combined residual scaffold, not yet a combined nonlinear solver. The
next step is to build a solve vector over:

```text
log rho_l^I
log rho_l^N
phase-fraction logit
nematic modal coefficients
nematic beta lambda_1
```

and run a damped least-squares/Newton attempt on the full combined residual.
