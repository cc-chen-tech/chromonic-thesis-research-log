# Chapter 6: continuation residual and fractionation ledger

## Question

The anchored parent-density continuation gave a two-point branch, but a single
`max_abs_residual` is not enough to decide what is missing from a true
cloud-shadow binodal. The next step is to expose the branch residual by block:
pressure equality, length-resolved chemical-potential equality, cloud ODF
stationarity, shadow ODF stationarity, and length fractionation.

## Method

I extended
`Chapter6EffectiveExcludedCellPairMatrixAnchoredBarrierParentDensityContinuation`
with per-point arrays:

```text
final_pressure_residuals
final_max_chemical_potential_residuals
final_cloud_stationarity_residuals
final_shadow_stationarity_residuals
isotropic_mean_lengths
nematic_mean_lengths
fractionation_ratios
```

These are extracted directly from each corrected point's final coupled residual.
No second diagnostic formula is introduced.

## Reproducible check

Run:

```bash
PYTHONPATH=src:. python scripts/check_chapter6_arbitrary_orientation_entropy_closure.py
```

The continuation block now reports:

```text
parent_density_scale_factors=1,1.05
final_max_abs_residuals=1.14038205972e-05,1.21815774826e-06
final_pressure_residuals=-1.14038205972e-05,-3.35787854411e-07
final_max_chemical_potential_residuals=7.80668521916e-06,2.5563889583e-07
final_cloud_stationarity_residuals=7.23365626079e-09,7.94842039756e-09
final_shadow_stationarity_residuals=7.69845258998e-06,1.21815774826e-06
isotropic_mean_lengths=2.5,2.5
nematic_mean_lengths=2.50000167877,2.50000006177
fractionation_ratios=1.00000067151,1.00000002471
```

The targeted regression is:

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter6_entropy.py -k "parent_density_continuation_tracks_branch"
```

It checks that each ledger array has one entry per branch point, that pressure,
chemical-potential, and stationarity block residuals are bounded by the point's
reported maximum residual, and that the reported fractionation ratio equals
`nematic_mean_length / isotropic_mean_length`.

## Interpretation

The block decomposition shows what the current prescribed-scale continuation
has and has not solved:

```text
scale 1.00 controlling block: pressure residual = -1.14038205972e-05
scale 1.05 controlling block: shadow stationarity = 1.21815774826e-06
```

The chemical-potential block is already below the max residual at both points.
The cloud stationarity block is much smaller than the shadow stationarity block.
The current fractionation signal is very weak:

```text
fractionation ratios = 1.00000067151, 1.00000002471
```

This is a useful diagnostic, not a final physical prediction. It says the next
binodal continuation should not merely reduce a scalar max norm; it should solve
pressure, length-resolved chemical potentials, and both ODF stationarity blocks
together while allowing the parent density and phase fraction to move.
