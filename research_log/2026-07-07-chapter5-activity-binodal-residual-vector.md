# Chapter 5: activity binodal residual vector

## Question

The Chapter 5 activity continuation already closes the local cloud-shadow/modal
residual to small values and records length fractionation. The missing solver
interface is a single residual vector that also carries the parent lever rule,
so the next binodal solve can treat parent reconstruction and modal
self-consistency as one object.

## Method

I added `diagnose_chapter5_landau_seeded_activity_binodal_residual_vector`. For
one corrected activity cloud-shadow/modal continuation point and a parent
length distribution, it returns:

```text
[
  cloud-shadow chemical-potential and pressure residuals,
  modal H/lambda self-consistency residuals,
  cloud stationarity residuals,
  shadow stationarity residuals,
  normalized parent lever-rule residuals
]
```

The lever-rule block uses normalized length fractions:

```text
p_parent = (1 - phi_N) x_cloud + phi_N x_shadow
```

This keeps the diagnostic separate from the still-internal log-density scale of
the current activity branch.

## Reproducible check

Run:

```bash
PYTHONPATH=src:. python scripts/check_chapter5_landau_seeded_activity_iterated_scaled_cloud_shadow_modal_continuation.py
```

The new block reports:

```text
residual_kind=activity_cloud_shadow_modal_binodal_residual_vector
block_labels=cloud_shadow,modal_self_consistency,cloud_stationarity,shadow_stationarity,lever_rule
residual_vector_size=54
coupled_residual_size=42
phase_fraction_candidate=0.500000000004
phase_fraction_identifiability=7.5547695858e-06
max_abs_coupled_residual=1.01871128777e-06
max_abs_lever_rule_residual=2.77555756156e-17
max_abs_residual=1.01871128777e-06
next_problem=solve_activity_binodal_unknowns_with_modal_residual_vector
```

The targeted regression is:

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_residual.py -k "activity_binodal_residual_vector_appends_lever_rule_block"
```

It verifies the block labels, vector size, preservation of the existing coupled
residual, lever-rule residual definition, phase-fraction candidate, and max
residual accounting.

## Interpretation

This is not a completed physical concentration phase diagram. It is the
residual object needed to make the next solve well posed. The current test uses
the midpoint of the corrected cloud/shadow normalized length distributions as a
diagnostic parent, so the lever-rule residual is zero by construction and
`phi_N` is essentially `0.5`.

The useful conclusion is structural: Chapter 5 now has an explicit residual
interface that joins the nonlinear `H(theta), beta lambda_1` modal closure to
the I-N/binodal lever rule. The next implementation target is to replace the
diagnostic parent with the physical parent variables and solve the resulting
activity/parent-density/phase-fraction system directly.
