# Chapter 5 Density/Fraction Coexistence Family

## Question

The branch scan promoted the positive penalty into the coexistence residual, but
still fixed total molecular density and nematic fraction. The next natural
question is whether the current reduced equations can select a unique phase
fraction once pressure equality and low-order chemical-potential closure are
enforced.

This note tests that directly.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_density_fraction_family.py
```

## Output

```text
chapter5_density_fraction_coexistence_family
beta=1.0
stacking_energy=1.4
lmax=12
critical_d_rho=3.80780557159
d_rho=4.56936668591
aggregate_density=2
penalty_kind=linear
is_degenerate=True

nematic_fraction	total_molecule_density	pressure_residual	phase_fraction_residual	target_linear_shift	fractionation_ratio	low_order_converged	max_corrected_residual
0.25	2.1369810247	0	0	0.000661668225711	1.00270600864	True	1.37189218319e-12
0.5	2.13842571964	0	0	0.000661668225711	1.00270600864	True	1.37189218319e-12
0.75	2.13987041457	0	0	0.000661668225711	1.00270600864	True	1.37189218319e-12
```

## Interpretation

Under the current reduced pressure model,

```text
Pi = aggregate_density
```

pressure equality fixes equal aggregate densities in the two phases. Once that
is true, changing the nematic phase fraction only changes the implied global
total molecular density:

```text
rho_total = rho_agg [(1 - phi_N) <l>_I + phi_N <l>_N]
```

The low-order chemical-potential closure and the required linear penalty are
unchanged across the scanned phase fractions. Therefore the current scaffold
does not select a unique phase fraction. It gives a one-parameter family:

```text
phi_N free
rho_total implied by phi_N
pressure residual = 0
constant/linear chemical-potential residual = 0
```

This is useful because it identifies the missing equation. A true binodal needs
either:

```text
density-dependent pressure/free-energy terms
finite-density excluded-volume corrections in the phase pressure
or a full tangent-plane/free-energy construction rather than ideal aggregate pressure
```

## Boundary

This is not the final I-N binodal. It is a finite-dimensional degeneracy
diagnostic showing why the previous fixed-density/fixed-fraction scaffold cannot
be promoted to a unique phase-fraction root without additional physics.

The next mathematical step is to add a density-dependent phase pressure term
consistent with the same free-energy correction family, then rerun this
density/fraction family check. The degeneracy should break only when the
pressure depends on more than the ideal aggregate density.
