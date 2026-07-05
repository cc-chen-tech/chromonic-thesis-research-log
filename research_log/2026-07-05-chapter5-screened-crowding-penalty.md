# Chapter 5 Screened Crowding Penalty

## Question

The unified free-energy sign ledger showed that the current low-order I-N
coexistence residual needs a positive nematic length penalty:

```text
Delta mu_l^N ~= +k l
k = 6.61668225711e-4
```

The Onsager/Parsons-Lee corrections explored so far do not supply that sign
under the current reduced convention. This note tests the first explicitly
positive solvent/counterion/crowding-style penalty family.

## Model

Use a screened positive chemical-potential penalty:

```text
Delta mu_l^N = a (1 - exp[-l / l_s])
```

The raw shape is positive and saturating. For the low-order coexistence
projection, its constant affine component is treated as a phase gauge and
subtracted:

```text
project[Delta mu_l^N] = a0 + k l + curvature_l
gauge_adjusted_Delta mu_l^N = Delta mu_l^N - a0
```

The amplitude `a` is chosen so that the affine linear coefficient equals the
measured target `k`.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_screened_crowding_penalty.py
```

## Current Output

For `beta = 1`, `J = 1.4`, `Lmax = 12`,
`d_rho = 1.2 d_rho_crit = 4.56936668591`, total molecule density
`2.13755890267`, nematic fraction `0.5`, and screening length `l_s = 4`:

```text
chapter5_screened_crowding_penalty
beta=1.0
stacking_energy=1.4
lmax=12
critical_d_rho=3.80780557159
d_rho=4.56936668591
total_molecule_density=2.13755890267
nematic_fraction=0.5
aggregate_density=1.99918929429
correction_kind=screened_nematic_penalty
screening_length=4
amplitude=0.0108446500299
target_linear_shift=0.000661668225711
raw_affine_projection=0.0035203897334,0.000661668225711
gauge_adjusted_affine_projection=-1.31934038479e-18,0.000661668225711
corrected_projection_coefficients=-1.36593635852e-12,3.30590177632e-19
low_order_converged=True
max_corrected_chemical_potential_residual=0.00178322986599
```

## Interpretation

This correction has the right sign and can match the required low-order scale:

```text
target k = +6.61668225711e-4
screened projected k = +6.61668225711e-4
```

The raw chemical-potential shifts are all positive, so the term is consistent
with a nematic long-aggregate penalty rather than an attraction. After removing
the constant gauge piece, the low-order projected coexistence residual closes
to numerical tolerance.

The tradeoff is curvature:

```text
max high-order residual ~= 1.78e-3
```

That curvature is larger than the previous Parsons-Lee quadratic diagnostic at
the same branch point. Therefore a single screened saturating shape with
`l_s = 4` is a sign-correct scaffold, not yet a good physical closure.

## Next Step

Scan the screening length and compare against other positive penalty shapes:

```text
linear:      +a l
screened:    +a (1 - exp[-l / l_s])
surface-like:+a l^p, 0 < p < 1
```

The acceptance criterion should not only match the low-order slope. It should
minimize high-order curvature while keeping the correction positive under the
raw physical parameterization.
