# Chapter 5 Parsons-Lee Length-Penalty Diagnostic

## Question

The named nematic length-penalty correction closed the low-order Chapter 5 I-N
coexistence target with

```text
Delta mu_l^N = k l
k = 6.61668225711e-4
```

That was still a surrogate. This note asks whether a finite-density
Parsons-Lee-style excluded-volume correction can supply the same low-order
length scale.

## Model

Use the existing finite-density proxy

```text
G(phi) = (1 - 3 phi / 4) / (1 - phi)^2
Delta mu_l^N = strength * (G(phi) - 1) * (l / l0)^2
```

and choose `phi` so that the affine projection of this quadratic length shape
has the same linear coefficient as the named length penalty. The constant
projection is treated as a gauge-like phase offset and subtracted before
testing the low-order residual:

```text
project[Delta mu_l^N] = a0 + k l + curvature_l
gauge_adjusted_Delta mu_l^N = Delta mu_l^N - a0
```

This is not a full Parsons-Lee free energy. It is a diagnostic bridge from the
measured low-order coexistence target to a finite-density correction family.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_parsons_lee_length_penalty.py
```

## Current Output

For `beta = 1`, `J = 1.4`, `Lmax = 12`,
`d_rho = 1.2 d_rho_crit = 4.56936668591`, total molecule density
`2.13755890267`, and nematic fraction `0.5`:

```text
chapter5_parsons_lee_length_penalty
beta=1.0
stacking_energy=1.4
lmax=12
critical_d_rho=3.80780557159
d_rho=4.56936668591
total_molecule_density=2.13755890267
nematic_fraction=0.5
aggregate_density=1.99918929429
correction_kind=parsons_lee_length_penalty
strength=1
length_scale=1
packing_fraction=4.07160550822e-05
parsons_lee_scale=1.00005089756
excess_scale=5.08975558239e-05
target_linear_shift=0.000661668225711
raw_affine_projection=-0.00154389252189,0.000661668223665
gauge_adjusted_affine_projection=-1.34823105015e-19,0.000661668223665
corrected_projection_coefficients=-1.36593559694e-12,-2.04589715954e-12
low_order_converged=True
max_corrected_chemical_potential_residual=0.000933121850477
```

## Interpretation

The finite-density quadratic shape can reproduce the low-order linear scale:

```text
target k = 6.61668225711e-4
Parsons-Lee projected k = 6.61668223665e-4
```

After subtracting the constant gauge component, the low-order projected
coexistence residual is closed to numerical tolerance. But the full
length-resolved residual is not closed:

```text
max high-order residual ~= 9.33e-4
```

This is useful because it separates two claims:

```text
finite-density corrections can supply the right low-order scale
the raw quadratic proxy leaves a measurable higher-moment length signature
```

The very small fitted packing fraction also should not be overinterpreted. It
comes from the current unnormalized `l^2` proxy and the finite `Lmax = 12`
length grid, not from a calibrated chromonic volume fraction.

## Next Step

Replace this projection-matched proxy with a true modified Parsons-Lee
contribution in the Chapter 5 ODF/free-energy calculation. The next diagnostic
should answer:

```text
does the physical Parsons-Lee free-energy derivative produce the same sign?
does it keep pressure and molecule conservation closed?
does it reduce the high-order length curvature residual?
does it change the nematic length distribution in a physically acceptable way?
```
