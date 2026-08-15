# Chapter 6 Molecular/Osmotic Grid Refinement

## Question

The phase-dependent molecular/osmotic Chapter 6 root is the first nontrivial
length-fractionating cloud/shadow solution in this branch. The immediate risk
is that the result could be a coarse angular-grid artifact.

## Check

The diagnostic reruns the same root with

```text
k_N = -0.10
omega_N = 0.03
```

on two angular resolutions:

```text
candidate: 24 polar points, 96 azimuth points
reference: 32 polar points, 128 azimuth points
```

Both roots solve the same fixed-parent cloud/shadow equations, including
converged ODFs at every residual evaluation.

## Numerical Result

Command:

```bash
PYTHONPATH=src python3 scripts/scan_chapter6_polydisperse_orientation_entropy.py
```

The refinement section reports

```text
max_residual=9.28146448587e-14
candidate_fractionation_ratio=1.05488528828
reference_fractionation_ratio=1.05488525253
fractionation_ratio_error=3.57498854964e-08
max_cloud_density_error=5.86374680756e-09
max_shadow_density_error=4.46727200024e-09
```

## Interpretation

The nontrivial fractionation signal is stable under this first grid refinement.
The candidate and reference roots agree far below the scale of the signal:

```text
fractionation signal: 5.49e-2 above unity
grid error:          3.57e-8
```

## Boundary

This still does not make the mechanism predictive. The calibrated
`k_N, omega_N` response must be derived from solvent, counterion, crowding,
screening, or effective-stacking physics, then checked under length-cutoff and
parameter refinements.
