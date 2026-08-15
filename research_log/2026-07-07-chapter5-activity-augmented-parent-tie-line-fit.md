# Chapter 5: activity augmented parent tie-line fit

## Question

The augmented phase table gives an I-N tie-line for each activity point. The
remaining parent-controlled binodal question is whether an external parent
length distribution lies on that fixed tie-line, or whether the phase states
must move.

This is the next gate before treating parent density/activity as external
controls.

## Method

I added
`diagnose_chapter5_landau_seeded_activity_augmented_parent_tie_line_fit`. Given
one augmented phase-table row and an external normalized parent distribution,
it solves the one-dimensional least-squares projection:

```text
p_parent(l) ~= (1 - phi) p_iso(l) + phi p_nem(l)
```

with `phi` clamped to `[0, 1]`. It records the best phase fraction, the
reconstructed parent distribution, and the residual norm.

## Reproducible check

Run:

```bash
PYTHONPATH=src:. python scripts/check_chapter5_landau_seeded_activity_iterated_scaled_cloud_shadow_modal_continuation.py
```

The tie-line block reports:

```text
chapter5_landau_seeded_activity_augmented_parent_tie_line_fit
on_tie_fit_kind=activity_augmented_parent_tie_line_fit
on_tie_best_phase_fraction=0.499999999995
on_tie_max_abs_lever_rule_residual=2.77555756156e-17
on_tie_l2_lever_rule_residual=2.91258671015e-17
on_tie_on_tie_line=1
perturbed_best_phase_fraction=1
perturbed_max_abs_lever_rule_residual=0.000990240307972
perturbed_l2_lever_rule_residual=0.00134233681685
perturbed_on_tie_line=0
next_problem=solve_parent_controlled_augmented_binodal
```

The targeted regression is:

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_residual.py -k "activity_augmented_parent_tie_line_fit"
```

## Interpretation

The on-tie parent is recovered with floating-point residual. The perturbed
parent cannot be explained by changing only the phase fraction: the best fit
runs to the nematic endpoint and still leaves a `9.9e-4` max lever-rule
residual.

This turns the next Chapter 5 task into a concrete root problem: for a physical
external parent distribution, move the isotropic/nematic phase states and
activity variables, not just the phase fraction, until the augmented binodal
residual and parent lever rule close together.
