# Chapter 5: augmented activity binodal Newton corrector

## Question

The previous step showed that the augmented activity binodal residual supports
one damped Gauss-Newton descent step. The next question is whether that step can
be turned into a reusable local corrector for the finite Chapter 5 binodal
system:

```text
R(state_vector, phase_fraction_logit; parent) = 0
```

## Method

I added
`diagnose_chapter5_landau_seeded_activity_augmented_binodal_newton_corrector`.
It iterates the same augmented unknown vector

```text
x = [log cloud densities, log shadow densities, modal variables,
     beta lambda_1, phase_fraction_logit]
```

and at each iteration:

1. evaluates the 54-component augmented residual;
2. finite-differences the full `54 x 30` Jacobian;
3. solves the least-squares Newton direction;
4. accepts the first damped candidate that lowers the max residual;
5. appends the residual and damping histories.

This keeps the phase fraction inside the same finite root problem as the
cloud/shadow density and `H(theta), lambda_1` modal variables.

## Reproducible check

Run:

```bash
PYTHONPATH=src:. python scripts/check_chapter5_landau_seeded_activity_iterated_scaled_cloud_shadow_modal_continuation.py
```

The new corrector block reports:

```text
chapter5_landau_seeded_activity_augmented_binodal_newton_corrector
corrector_kind=activity_augmented_binodal_newton_corrector
unknown_vector_size=30
residual_size=54
jacobian_shape=54x30
iterations=1
accepted_steps=1
converged=1
damping_history=1
residual_history=1.01871128777e-06,9.1123236618e-08
initial_max_abs_residual=1.01871128777e-06
final_max_abs_residual=9.1123236618e-08
initial_phase_fraction=0.5
final_phase_fraction=0.498696248682
next_problem=continue_activity_augmented_binodal_branch
```

The targeted regression is:

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_residual.py -k "activity_augmented_binodal_newton_corrector"
```

## Interpretation

This is a concrete advance toward the Chapter 5 I-N coexistence closure: the
combined state/phase-fraction residual is no longer just evaluable, and no
longer only has a one-shot descent step. It now has a reusable local corrector
with monotone residual history and an explicit convergence threshold.

The result is still local. The parent distribution is the diagnostic midpoint
parent inherited from the corrected cloud-shadow/modal point. The next required
closure is to put this corrector inside a continuation loop over physical
parent density and activity, then extract the actual binodal, phase fraction,
and length-fractionation curves.
