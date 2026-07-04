# Pressure-Matched Phase Residual

## Question

The first phase diagnostic compared the isotropic stack baseline against the
current coupled nematic fixed point directly. That raw comparison mixes two
effects:

```text
1. osmotic-pressure mismatch,
2. length-dependent aggregate chemical-potential mismatch.
```

A later I-N coexistence root solver needs to separate these. Under the current
ideal-aggregate diagnostic, scaling all candidate `n_l` by a common factor
scales `Pi = sum_l n_l` by that factor and shifts every `mu_l` by
`log(scale)`.

## Implementation

The new `pressure_matched_residual(reference, candidate)` computes:

```text
scale = Pi_reference / Pi_candidate
Delta mu_l^matched = mu_l,candidate + log(scale) - mu_l,reference
Delta Pi^matched = 0
```

This removes the trivial pressure offset while preserving the length-dependent
part of the mismatch.

## Checks

The automated tests verify:

- two stack-only diagnostics with different total molecule counts have zero
  pressure-matched chemical-potential residual,
- a candidate with nonzero length-dependent log factors keeps a nonzero
  pressure-matched residual.

## Result

Command:

```bash
PYTHONPATH=src python3 scripts/check_phase_diagnostics.py
```

Output:

```text
pressure_matched_residual
pressure_scale_factor        max_delta_mu_l  delta_osmotic_pressure
1.366818259182       9.039642701801  0.000000000000

length  pressure_matched_delta_mu_l
1       1.807928587254
2       3.615857128188
3       5.423785652419
4       7.231714176426
5       9.039642701801
```

## Interpretation

Pressure matching alone does not bring the current isotropic and nematic
diagnostics near coexistence. The remaining residual is strongly length
dependent, which is exactly the signature that the later I-N calculation must
allow true length fractionation between `n_iso,l` and `n_nem,l` rather than
trying to match only a single average length.

The next step should introduce a small finite-dimensional coexistence target,
for example matching a selected pair of low-order chemical-potential moments
plus osmotic pressure, before attempting a full binodal curve.
