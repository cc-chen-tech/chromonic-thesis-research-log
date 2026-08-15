# Chapter 6: explicit binodal residual vector

## Question

The anchored continuation now reports phase residuals, ODF stationarity, and
the parent lever-rule diagnostic. The next step toward a true cloud-shadow
binodal is to combine those pieces into one residual vector that can be passed
to a root or continuation solver.

## Method

I added
`chapter6_effective_excluded_cell_pair_matrix_binodal_residual_vector`. For a
corrected anchored multimode point and a parent length distribution, it returns
one block-structured vector:

```text
[
  pressure residual,
  length-resolved chemical-potential residuals,
  cloud ODF stationarity residuals,
  shadow ODF stationarity residuals,
  parent lever-rule residuals
]
```

The parent lever-rule block is computed by the same helper used by the
continuation ledger:

```text
p_parent = (1 - phi_N) x_cloud + phi_N x_shadow
```

so the single-point residual vector and the branch ledger cannot silently drift
apart.

## Reproducible check

Run:

```bash
PYTHONPATH=src:. python scripts/check_chapter6_arbitrary_orientation_entropy_closure.py
```

The new block reports:

```text
solver_kind=pair_matrix_cloud_shadow_binodal_residual_vector
block_labels=pressure,chemical_potentials,cloud_stationarity,shadow_stationarity,lever_rule
residual_vector_size=165
phase_residual_vector=-1.14038205972e-05,-7.80668521916e-06,-2.53651284599e-06
lever_rule_residuals=0,0
reconstructed_parent_fractions=0.75,0.25
phase_fraction_candidate=0
phase_fraction_identifiability=8.3938664136e-07
max_phase_residual=1.14038205972e-05
max_cloud_stationarity_residual=7.23365626079e-09
max_shadow_stationarity_residual=7.69845258998e-06
max_lever_rule_residual=0
max_abs_residual=1.14038205972e-05
next_problem=solve_binodal_unknowns_instead_of_diagnosing_corrected_point
```

The targeted regression is:

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter6_entropy.py -k "binodal_residual_vector_adds_lever_rule"
```

It verifies the block labels, vector length, pressure/chemical-potential block,
lever-rule residual definition, admissible phase-fraction candidate, and max
residual accounting.

## Interpretation

This is a structural step toward the Chapter 6 binodal solve. The residual is
now one explicit object instead of several printed diagnostics. For the current
first branch point, the 165-dimensional vector is controlled by pressure:

```text
max_abs_residual      = 1.14038205972e-05
max_phase_residual    = 1.14038205972e-05
max_shadow_stationary = 7.69845258998e-06
max_lever_rule        = 0
```

The zero lever-rule residual is not evidence of a physical two-phase binodal;
it occurs because cloud and shadow length fractions are nearly identical, with
`phase_fraction_identifiability = 8.3938664136e-07`. The next implementation
target is therefore a genuine root or pseudo-arclength continuation solve over
the unknowns that can separate the two phase compositions, rather than another
diagnostic evaluation at a prescribed parent-density scale.
