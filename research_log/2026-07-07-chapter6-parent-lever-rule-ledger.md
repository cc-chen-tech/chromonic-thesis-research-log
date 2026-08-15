# Chapter 6: parent lever-rule ledger for anchored continuation

## Question

The anchored parent-density continuation now reports pressure,
chemical-potential, ODF-stationarity, and fractionation residuals. A true
cloud-shadow binodal also needs a lever rule: the parent length distribution
must be reconstructed from cloud and shadow distributions with a nematic phase
fraction.

The current continuation prescribes parent-density scale externally, so the
next diagnostic is to ask whether the corrected cloud/shadow length fractions
actually determine a phase fraction.

## Method

For each corrected branch point, I added a one-dimensional least-squares
lever-rule diagnostic:

```text
p_parent = (1 - phi_N) x_cloud + phi_N x_shadow
```

where `x_cloud` and `x_shadow` are the normalized corrected length fractions.
The ledger records:

```text
parent_phase_fraction_candidates
parent_fraction_reconstruction_max_errors
phase_fraction_identifiability = max_l |x_shadow,l - x_cloud,l|
```

If the two phase compositions are nearly identical, the candidate phase fraction
is clipped to the admissible interval `[0,1]`, but the identifiability metric
records that the lever rule is nearly degenerate.

## Reproducible check

Run:

```bash
PYTHONPATH=src:. python scripts/check_chapter6_arbitrary_orientation_entropy_closure.py
```

The anchored continuation block reports:

```text
parent_density_scale_factors=1,1.05
parent_phase_fraction_candidates=0,0
parent_fraction_reconstruction_max_errors=0,0
phase_fraction_identifiability=8.3938664136e-07,3.08873959742e-08
fractionation_ratios=1.00000067151,1.00000002471
```

The targeted regression is:

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter6_entropy.py -k "parent_density_continuation_tracks_branch"
```

It checks that the phase-fraction candidates are in `[0,1]`, the parent
composition reconstruction error is below `1e-5`, and the branch explicitly
records that the current cloud/shadow length fractions are nearly
indistinguishable.

## Interpretation

This is an important negative/diagnostic result. The current anchored
continuation is thermodynamically close in pressure, chemical potentials, and
ODF stationarity, but it still does not produce a strong length-fractionated
cloud-shadow pair:

```text
fractionation ratios              = 1.00000067151, 1.00000002471
phase-fraction identifiability    = 8.3938664136e-07,3.08873959742e-08
```

The parent can be reconstructed because both phases essentially have the parent
composition. That means this branch is not yet a physical two-phase binodal
with an identifiable phase fraction. The next binodal solve must include either
a stronger fractionating mechanism or a continuation parameter that separates
the cloud and shadow length distributions while preserving pressure,
chemical-potential, and ODF stationarity closure.
