# Chapter 5 Density/Fraction Residual

## Question

The density/fraction family diagnostic showed that the current ideal-pressure
coexistence scaffold is underdetermined. This note makes the low-order root
vector explicit.

The residual variables are:

```text
rho_I, rho_N, phi_N, k
```

where `rho_I` and `rho_N` are aggregate densities, `phi_N` is the nematic phase
fraction, and `k` is the linear nematic chemical-potential shift. The evaluated
low-order residual components are:

```text
pressure equality
global molecular conservation
phase-fraction admissibility
chemical-potential constant projection
chemical-potential linear projection
```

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
```

## Interpretation

The explicit root vector confirms the degeneracy:

```text
rho_I = rho_N = 2
k = 6.61668225711e-4
phi_N in {0.25, 0.5, 0.75}
rho_total chosen by the lever rule
```

all give the same near-zero pressure and chemical-potential low-order
residuals. If the wrong `rho_total` is paired with `phi_N`, the global
conservation residual becomes nonzero.

So the residual evaluator is now ready for a real root solver, but the current
physics still lacks a term that makes the root isolated. In the ideal-pressure
scaffold, the equations constrain the lever-rule surface rather than selecting
one point on it.

## Next Step

Add a non-ideal pressure/free-energy contribution to the same residual vector.
The immediate target is not a full calibrated model, but a controlled test:

```text
ideal pressure       -> continuum of zero residuals
non-ideal pressure   -> isolated residual root, if the added term is sufficient
```

Only after that should this scaffold be called a reduced binodal solver.
