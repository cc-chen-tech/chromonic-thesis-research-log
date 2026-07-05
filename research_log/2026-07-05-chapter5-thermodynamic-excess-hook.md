# Chapter 5 Thermodynamic Excess Hook

## Question

The previous non-ideal pressure hook changed only the pressure residual. A
thermodynamically consistent non-ideal term should contribute to both pressure
and chemical potentials.

This note adds the first such scaffold:

```text
f_ex(rho) = a rho^2
mu_ex(rho) = d f_ex / d rho = 2 a rho
Pi_ex(rho) = rho mu_ex - f_ex = a rho^2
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

pressure_hook	isotropic_aggregate_density	nematic_aggregate_density	pressure_quadratic_coefficient	excess_free_energy_quadratic_coefficient	pressure_residual	constant_residual	linear_residual	max_abs_residual
ideal_split	1.9	2.1	0	0	0.2	0.100083458556	-2.26810983522e-16	0.2
pressure_only_split	1.9	2.1	0.25	0	0.4	0.100083458556	-2.26810983522e-16	0.4
thermo_excess_split	1.9	2.1	0	0.25	0.4	0.200083458556	-2.26810983522e-16	0.4
```

## Interpretation

The pressure-only hook and the thermodynamic excess hook give the same pressure
shift for the tested density split:

```text
Delta Pi = a (rho_N^2 - rho_I^2) = 0.2
```

but only the thermodynamic excess hook also shifts the constant
chemical-potential residual:

```text
Delta mu = 2 a (rho_N - rho_I) = 0.1
```

This verifies that the residual vector can now distinguish a standalone
pressure correction from a free-energy-derived correction.

## Boundary

The equal-density family is still not broken by this aggregate-density-only
term:

```text
rho_I = rho_N
```

makes both `Delta Pi` and `Delta mu` vanish for any phase fraction. Thus this is
a thermodynamic consistency step, not a solved binodal.

The next physical term must depend on phase structure, orientation, length
distribution, solvent/counterion environment, or finite-density excluded-volume
content differently in the isotropic and nematic phases. A scalar aggregate
density excess free energy alone cannot select `phi_N`.
