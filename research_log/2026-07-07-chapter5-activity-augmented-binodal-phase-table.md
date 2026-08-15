# Chapter 5: activity augmented binodal phase table

## Question

The augmented branch corrector records phase fraction and residual closure, but
the phase distributions were still implicit in the final solver state. The next
step is to turn the final corrected state into a phase table that directly
reports isotropic/nematic length distributions and fractionation.

## Method

I added
`diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table`. It
takes an augmented branch corrector and, for each corrected activity point:

1. reads the final unknown vector from the augmented Newton corrector;
2. exponentiates the cloud and shadow log-density blocks;
3. assigns cloud/shadow to isotropic/nematic phases from the phase labels;
4. normalizes each length distribution;
5. computes phase mean lengths and the nematic/isotropic fractionation ratio.

This makes the table use the final augmented-corrector state rather than the
pre-augmented continuation point.

## Reproducible check

Run:

```bash
PYTHONPATH=src:. python scripts/check_chapter5_landau_seeded_activity_iterated_scaled_cloud_shadow_modal_continuation.py
```

The phase-table block reports:

```text
chapter5_landau_seeded_activity_augmented_binodal_phase_table
table_kind=activity_augmented_binodal_phase_table
row_count=2
activity_values=1.48722917767,14.0238523914
phase_fractions=0.498696248682,0.499633756744
isotropic_mean_lengths=1.1028899703,1.10069147372
nematic_mean_lengths=1.10290011583,1.10073146763
fractionation_ratios=1.00000919905,1.00003633526
final_max_abs_residuals=9.1123236618e-08,1.5379635207e-07
converged_flags=1,1
max_final_abs_residual=1.5379635207e-07
next_problem=render_activity_parent_phase_fraction_diagram
```

The targeted regression is:

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_residual.py -k "activity_augmented_binodal_phase_table"
```

## Interpretation

This is the first Chapter 5 artifact that directly combines:

```text
activity,
phase fraction,
final isotropic length distribution,
final nematic length distribution,
mean-length fractionation,
augmented residual closure.
```

It still inherits the diagnostic midpoint parent from the branch corrector.
The next theoretical/numerical step is to use parent density and activity as
external continuation variables, then render this same table for a physical
parent-controlled phase diagram.
