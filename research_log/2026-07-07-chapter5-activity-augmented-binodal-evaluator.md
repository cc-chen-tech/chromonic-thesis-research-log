# Chapter 5: augmented activity binodal evaluator

## Question

The previous Chapter 5 activity binodal residual vector appended a normalized
lever-rule block to an already corrected point. That was a useful structural
diagnostic, but the next solver needs an evaluator: given an unconstrained
state vector and a phase-fraction variable, return the full residual.

## Method

I added `diagnose_chapter5_landau_seeded_activity_augmented_binodal_residual_vector`.
It evaluates:

```text
state = [
  log cloud aggregate densities,
  log shadow aggregate densities,
  modal H coefficients,
  beta lambda_1
]
phase_fraction = sigmoid(phase_fraction_logit)
```

and returns the same block layout:

```text
[
  cloud-shadow chemical-potential and pressure residuals,
  modal H/lambda self-consistency residuals,
  cloud stationarity residuals,
  shadow stationarity residuals,
  normalized parent lever-rule residuals
]
```

This is the first Chapter 5 activity-binodal interface that is directly
solver-facing: the unknown vector is explicit, including the phase fraction.

## Reproducible check

Run:

```bash
PYTHONPATH=src:. python scripts/check_chapter5_landau_seeded_activity_iterated_scaled_cloud_shadow_modal_continuation.py
```

The augmented block reports:

```text
residual_kind=activity_cloud_shadow_modal_augmented_binodal_residual_vector
block_labels=cloud_shadow,modal_self_consistency,cloud_stationarity,shadow_stationarity,lever_rule
state_vector_size=29
phase_fraction_logit=0
phase_fraction=0.5
residual_vector_size=54
coupled_residual_size=42
phase_fraction_identifiability=7.5547695858e-06
max_abs_coupled_residual=1.01871128777e-06
max_abs_lever_rule_residual=0
max_abs_residual=1.01871128777e-06
next_problem=newton_solve_activity_parent_phase_fraction_binodal
```

The targeted regression is:

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_residual.py -k "activity_augmented_binodal_evaluator_uses_state_and_phase_fraction"
```

It checks that the evaluator preserves the corrected coupled residual when fed
the corrected state vector, appends a length-resolved lever-rule block, exposes
the phase-fraction variable, and reports consistent max residual accounting.

## Interpretation

This is still not the completed physical concentration phase diagram. The test
uses a midpoint parent distribution, so the lever-rule block closes exactly at
`phase_fraction = 0.5`.

The useful advance is that Chapter 5 now has a function of explicit unknowns:

```text
R(state_vector, phase_fraction_logit; parent) -> residual_vector
```

The next implementation step can be an actual Newton or pseudo-arclength solve
over this evaluator, with physical parent-density/activity continuation rather
than a diagnostic midpoint parent.
