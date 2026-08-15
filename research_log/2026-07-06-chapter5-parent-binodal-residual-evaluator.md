# Chapter 5 Parent-Binodal Residual Evaluator

## Question

The previous binodal specification defined the real Chapter 5 target:

```text
mu_l^I = mu_l^N
Pi_I = Pi_N
rho_l^0 = (1 - v) rho_l^I + v rho_l^N
nematic ODF stationarity
```

The immediate implementation question is whether the code can evaluate that
full parent-distribution residual before attempting a nonlinear solver.

## Implementation

Added `Chapter5ParentBinodalResidual` and
`evaluate_chapter5_parent_binodal_residual(...)` to
`src/chromonic/chapter5_residual.py`.

The evaluator accepts:

```text
parent_aggregate_densities
isotropic Chapter5CoexistencePhaseState
nematic Chapter5CoexistencePhaseState
nematic_fraction
```

and returns:

```text
length-resolved lever-rule residuals
global molecule residual implied by the lever rule
length-resolved chemical-potential residuals
pressure residual
phase-fraction admissibility residual
isotropic/nematic stationarity residuals
```

The chemical-potential and pressure residuals are computed from the existing
phase-state free-energy ledger, so this remains inside the `F -> mu_l, Pi`
framework rather than adding a residual-only patch.

## Test

Added a focused test that constructs isotropic and nematic phase states from
the current Chapter 5 branch backend, builds a parent distribution by the
length-resolved lever rule, and then perturbs one parent length bin.

The test checks:

```text
max lever residual = 0 for the constructed parent
global molecule residual = 0 for the constructed parent
chemical-potential residual is still length-resolved
perturbing length l=3 by delta changes the molecule residual by 3 delta
```

## Verification

```text
git diff --check -- src/chromonic/chapter5_residual.py tests/test_chapter5_residual.py docs/open-problems.md research_log/2026-07-06-chapter5-in-binodal-root-specification.md
python3 -m py_compile src/chromonic/chapter5_residual.py tests/test_chapter5_residual.py
PYTHONPATH=src python3 -W error::RuntimeWarning -m pytest tests/test_chapter5_residual.py -k parent_binodal
PYTHONPATH=src python3 -W error::RuntimeWarning -m pytest tests/test_chapter5_residual.py -k "coexistence_residual or parent_binodal or low_order_coexistence_root"
```

All passed.

## Boundary

This is not yet a binodal solver. It is the residual surface that a later
Newton or least-squares solve must drive to zero. The next implementation step
is to choose a compact parameterization for `rho_l^I`, `rho_l^N`, `v`, and the
nematic modal state, then solve this residual while checking length and modal
cutoff stability.
