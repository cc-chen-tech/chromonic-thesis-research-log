# Chapter 5 Parent-Binodal Log-State Residual Vector

## Question

The parent-binodal residual can now evaluate proposed phase states, and the
phase states can be built from explicit `rho_l`. The next missing layer is a
solver-ready parameterization that keeps the variables admissible:

```text
rho_l^I > 0
rho_l^N > 0
0 < v < 1
```

## Implementation

Added:

```text
Chapter5ParentBinodalResidualVector
evaluate_chapter5_parent_binodal_residual_from_log_state(...)
```

The new interface accepts

```text
log rho_l^I
log rho_l^N
eta, with v = sigmoid(eta)
```

and returns the constructed isotropic/nematic phase states, the parent-binodal
residual object, and a flat fixed-ODF residual vector:

```text
[mu_l^I - mu_l^N for every l,
 Pi_I - Pi_N,
 rho_l^0 - (1 - v) rho_l^I - v rho_l^N for every l]
```

This is the direct input-output shape needed by a Newton or least-squares
solver while preserving positivity and interior phase fraction by construction.

## Test

The focused test compares the new log-state vector interface against the
explicit parent-binodal residual evaluator. It verifies:

```text
exp(log rho_l) reproduces the same phase densities
sigmoid(logit(v)) reproduces the intended phase fraction
the chemical-potential residual block matches the explicit residual
the pressure scalar is in the middle of the vector
the lever-rule residual block matches the explicit residual
max_abs_residual is the max norm of the flat vector
```

## Verification

```text
git diff --check -- src/chromonic/chapter5_residual.py tests/test_chapter5_residual.py docs/open-problems.md
python3 -m py_compile src/chromonic/chapter5_residual.py tests/test_chapter5_residual.py
PYTHONPATH=src python3 -W error::RuntimeWarning -m pytest tests/test_chapter5_residual.py -k "parent_binodal or phase_state_from_densities or log_state"
PYTHONPATH=src python3 -W error::RuntimeWarning -m pytest tests/test_chapter5_residual.py -k "coexistence_residual or parent_binodal or phase_state_from_densities or log_state or low_order_coexistence_root"
```

All passed.

## Boundary

This is still a fixed-ODF residual vector, not the final binodal solver. The
next step is to either:

1. attach this vector to a least-squares solve for `log rho_l^I`, `log rho_l^N`,
   and `eta`; or
2. extend the vector with nematic modal stationarity variables so that the ODF
   is solved simultaneously with fractionation.
