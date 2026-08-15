# Chapter 5: activity augmented binodal branch corrector

## Question

The augmented binodal Newton corrector now closes one midpoint-parent target.
The next question is whether the same corrector can be lifted from a single
point to the activity branch, so that phase fraction and length fractionation
are tracked together.

## Method

I added
`diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector`.
For each resolved point in an activity cloud-shadow/modal continuation, it:

1. rebuilds the isotropic reference diagnostic at that point's `d_rho`;
2. constructs the normalized parent distribution from cloud/shadow length
   fractions at a prescribed parent phase fraction;
3. runs the augmented Newton corrector on
   `R(state_vector, phase_fraction_logit; parent)`;
4. stores activity, final phase fraction, length-fractionation ratio, and
   residual history.

This keeps the activity continuation, length fractionation, and parent
phase-fraction residual in one branch-level ledger.

## Reproducible check

Run:

```bash
PYTHONPATH=src:. python scripts/check_chapter5_landau_seeded_activity_iterated_scaled_cloud_shadow_modal_continuation.py
```

The new branch block reports:

```text
chapter5_landau_seeded_activity_augmented_binodal_branch_corrector
ledger_kind=activity_augmented_binodal_branch_corrector
point_count=2
activity_values=1.48722917767,14.0238523914
phase_fractions=0.498696248682,0.499633756744
fractionation_ratios=1.00000925832,1.00003643593
initial_max_abs_residuals=1.01871128777e-06,1.74106925677e-06
final_max_abs_residuals=9.1123236618e-08,1.5379635207e-07
converged_flags=1,1
max_final_abs_residual=1.5379635207e-07
next_problem=continue_parent_density_activity_augmented_binodal
```

The targeted regression is:

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_residual.py -k "activity_augmented_binodal_branch_corrector"
```

## Interpretation

This moves Chapter 5 from a local augmented residual correction to a branch
ledger: for every resolved activity point, the code now records phase fraction,
length fractionation, and the final augmented binodal residual.

It is still not the final physical concentration phase diagram. The parent is
currently the normalized midpoint mixture of cloud/shadow length fractions. The
next closure is to promote parent density and activity to external controls and
run continuation on those controls, rather than only post-correcting midpoint
parents.
