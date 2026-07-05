# Chapter 5 Non-Ideal Pressure Hook

## Question

The explicit density/fraction residual showed that ideal aggregate pressure
leaves a zero-residual continuum. This note adds the first controlled
non-ideal pressure hook to the same residual vector:

```text
Pi(rho) = rho + a rho^2
```

This is a scaffold, not a complete thermodynamic model. A fully consistent
non-ideal term must also contribute to chemical potentials. The purpose here is
to give the density/fraction residual a switchable pressure interface.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_density_fraction_residual.py
```

## Output

```text
chapter5_low_order_density_fraction_residual
beta=1.0
stacking_energy=1.4
lmax=12
critical_d_rho=3.80780557159
d_rho=4.56936668591
aggregate_density=2
nematic_linear_shift=0.000661668225711

label	nematic_fraction	total_molecule_density	pressure_residual	global_molecule_residual	constant_residual	linear_residual	max_abs_residual
on_family	0.25	2.1369810247	0	0	-1.36779477948e-12	3.07822434946e-19	1.36779477948e-12
on_family	0.5	2.13842571964	0	0	-1.36779477948e-12	3.07822434946e-19	1.36779477948e-12
on_family	0.75	2.13987041457	0	0	-1.36779477948e-12	3.07822434946e-19	1.36779477948e-12
off_family	0.75	2.1369810247	0	0.00288938987506	-1.36779477948e-12	3.07822434946e-19	0.00288938987506

pressure_hook	isotropic_aggregate_density	nematic_aggregate_density	pressure_quadratic_coefficient	pressure_residual	max_abs_residual
ideal_split	1.9	2.1	0	0.2	0.2
nonideal_split	1.9	2.1	0.25	0.4	0.4
```

## Interpretation

The hook changes the pressure residual for unequal aggregate densities:

```text
Pi_N - Pi_I = (rho_N - rho_I) + a (rho_N^2 - rho_I^2)
```

For `rho_I = 1.9`, `rho_N = 2.1`, and `a = 0.25`, the pressure residual changes
from `0.2` to `0.4`.

However, this by itself does not break the equal-density continuum:

```text
rho_I = rho_N
```

still makes the pressure residual vanish for any phase fraction. This is
expected. A thermodynamically consistent non-ideal free-energy term must enter
both:

```text
pressure
chemical potentials
```

Only then can the density/fraction residual plausibly become an isolated
binodal root.

## Boundary

This note does not claim a solved binodal. It adds a tested hook for non-ideal
pressure to the explicit root vector. The next step is to add the matching
chemical-potential contribution from a single free-energy term, then check
whether the zero-residual continuum is broken.
