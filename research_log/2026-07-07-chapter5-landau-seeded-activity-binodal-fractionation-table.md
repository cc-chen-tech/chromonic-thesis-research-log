# Chapter 5: activity binodal and length-fractionation table

## Question

The dense predictor-corrected branch identifies which activity intervals are
resolved, but the result still lives as a continuation object. The next step
for the Chapter 5 I-N/fractionation problem is to render the resolved branch
as explicit isotropic/nematic table rows.

## Method

I added
`diagnose_chapter5_landau_seeded_activity_dense_binodal_fractionation_table`.
It consumes the resolved dense continuation and converts each cloud/shadow
point into I/N-labeled data:

```text
activity
interval index
isotropic aggregate length distribution
nematic aggregate length distribution
isotropic mean length
nematic mean length
nematic/isotropic mean-length fractionation
scaled, cloud-shadow, modal, and stationarity residuals
```

The table preserves `attempted_interval_indices` and
`rejected_interval_indices`, so unresolved activity intervals are not counted
as solved binodal points.

## Reproducible check

Run:

```bash
PYTHONPATH=src:. python scripts/check_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation.py
```

The binodal/fractionation table reports:

```text
table_kind=activity_binodal_fractionation_table
attempted_interval_indices=0,1,2
rejected_interval_indices=0
row_count=2
activity_values=1.48722917767,14.0238523914
fractionation_ratios=1.00000925832,1.00003643596
isotropic_mean_lengths=1.1028899493,1.1006914388
nematic_mean_lengths=1.10290016021,1.10073154355
max_final_scaled_residual=2.81609021582e-08
```

The rows are:

```text
interval=1
activity=1.48722917767
I_mean=1.1028899493
N_mean=1.10290016021
fractionation=1.00000925832
final_scaled=3.34702191361e-09
cloud_shadow_residual=1.42108547152e-14
stationarity_residual=1.01871128777e-06

interval=2
activity=14.0238523914
I_mean=1.1006914388
N_mean=1.10073154355
fractionation=1.00003643596
final_scaled=2.81609021582e-08
cloud_shadow_residual=1.42108547152e-14
stationarity_residual=1.73503421763e-06
```

The absolute aggregate-density totals printed by the script are internal
log-state-scaled values, not yet final physical concentration coordinates. The
current physical evidence is the closed residual ledger and the I/N
mean-length fractionation trend.

## Interpretation

This is the first explicit branch-level I/N fractionation table produced from
the Chapter 5 cloud-shadow/modal corrector. It makes progress on the thesis
I-N coexistence problem by exposing the resolved activity points as table rows
instead of only as solver states. It is still not a complete phase diagram:
the low-activity interval remains rejected, and the absolute density scale must
be tied back to physical concentration controls before making final binodal
claims.

