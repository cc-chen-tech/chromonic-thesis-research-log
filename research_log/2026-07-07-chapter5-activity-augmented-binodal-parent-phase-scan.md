# Chapter 5: activity augmented binodal parent phase scan

## Question

The augmented branch corrector closes a midpoint-parent target. The next
question is whether the same cloud-shadow/modal point can recover different
parent phase-fraction targets, rather than only the symmetric midpoint case.

This targets the lever-rule part of the I-N binodal problem:

```text
p_parent(l) = (1 - phi) p_cloud(l) + phi p_shadow(l)
```

where `phi` is the phase fraction to be solved together with the cloud/shadow
density and modal variables.

## Method

I added
`diagnose_chapter5_landau_seeded_activity_augmented_binodal_parent_phase_scan`.
For one resolved activity point it:

1. chooses several parent phase-fraction targets;
2. constructs the corresponding normalized parent length distributions;
3. initializes the phase-fraction logit at each target;
4. runs the augmented Newton corrector;
5. records final phase fraction, phase-fraction error, and residual closure.

## Reproducible check

Run:

```bash
PYTHONPATH=src:. python scripts/check_chapter5_landau_seeded_activity_iterated_scaled_cloud_shadow_modal_continuation.py
```

The scan block reports:

```text
chapter5_landau_seeded_activity_augmented_binodal_parent_phase_scan
scan_kind=activity_augmented_binodal_parent_phase_scan
parent_phase_fractions=0.25,0.5,0.75
final_phase_fractions=0.24687922995,0.498696248682,0.750526196817
phase_fraction_errors=-0.00312077005013,-0.00130375131765,0.000526196816743
initial_max_abs_residuals=1.01871128777e-06,1.01871128777e-06,1.01871128777e-06
final_max_abs_residuals=9.11193164807e-08,9.1123236618e-08,9.11250186118e-08
converged_flags=1,1,1
max_final_abs_residual=9.11250186118e-08
max_abs_phase_fraction_error=0.00312077005013
next_problem=continue_parent_phase_fraction_or_density
```

The targeted regression is:

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_residual.py -k "activity_augmented_binodal_parent_phase_scan"
```

## Interpretation

The augmented residual can now recover phase-fraction targets across an
interior parent-composition range, with max residual below `1e-7`. The recovered
phase fraction is not exact because the current cloud and shadow length
fractions are very close, so the lever rule has weak identifiability; the
maximum phase-fraction error is about `3.1e-3`.

This is still a diagnostic parent-mixture scan. The next step toward the thesis
binodal is to promote parent density and activity to external continuation
variables, rather than constructing parents only as mixtures of already
resolved cloud/shadow distributions.
