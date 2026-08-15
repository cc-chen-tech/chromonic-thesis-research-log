# Chapter 5: augmented activity binodal Gauss-Newton step

## Question

The augmented activity binodal evaluator now exposes

```text
R(state_vector, phase_fraction_logit; parent) -> residual_vector
```

The next question is whether this is only a bookkeeping object, or whether it
can actually support a Newton descent on the finite Chapter 5 binodal system.

## Method

I added
`diagnose_chapter5_landau_seeded_activity_augmented_binodal_gauss_newton_step`.
It builds the unconstrained unknown vector

```text
x = [state_vector, phase_fraction_logit]
```

where `state_vector` contains cloud/shadow log densities plus the modal
`H(theta)`/`beta lambda_1` variables. It then:

1. evaluates the augmented residual at `x`;
2. finite-differences all columns of the Jacobian;
3. solves the least-squares Newton direction with `np.linalg.lstsq`;
4. tries fixed dampings `1, 1/2, ..., 1/32`;
5. records the first candidate that lowers the max-norm residual.

This keeps the problem in a finite solver form without pretending that the full
nonlinear `H(theta)` equation has a closed analytic expression.

## Reproducible check

Run:

```bash
PYTHONPATH=src:. python scripts/check_chapter5_landau_seeded_activity_iterated_scaled_cloud_shadow_modal_continuation.py
```

The new block reports:

```text
chapter5_landau_seeded_activity_augmented_binodal_gauss_newton_step
step_kind=activity_augmented_binodal_gauss_newton_step
unknown_vector_size=30
residual_size=54
jacobian_shape=54x30
accepted_damping=1
step_accepted=1
initial_max_abs_residual=1.01871128777e-06
accepted_max_abs_residual=9.1123236618e-08
residual_reduction_factor=0.0894495208917
initial_phase_fraction=0.5
accepted_phase_fraction=0.498696248682
next_problem=iterate_activity_augmented_binodal_newton_or_continue
```

The targeted regression is:

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_residual.py -k "activity_augmented_binodal_gauss_newton_step"
```

## Interpretation

This is a real solver-level advance relative to the previous residual vector:
the parent phase fraction is now part of the unknown vector, the full augmented
Jacobian is evaluated, and one full Newton step lowers the residual by roughly
one order of magnitude.

It is not yet a completed I-N coexistence calculation. The parent distribution
is still the diagnostic midpoint parent, and this is only one damped
Gauss-Newton step. The next mathematical closure is:

```text
iterate R(state_vector, phase_fraction_logit; parent) = 0
```

and then continue the solution in physical parent density and activity, rather
than only checking a midpoint-parent residual.
