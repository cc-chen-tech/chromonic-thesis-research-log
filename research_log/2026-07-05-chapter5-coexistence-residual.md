# Chapter 5 I-N Coexistence Residual Scaffold

## Question

The single-phase branch work gives:

```text
isotropic branch diagnostics
nematic branch diagnostics
length probabilities p_l
internal orientational factors Z_l[H]
reduced free-energy components
```

The next unresolved thesis problem is I-N coexistence and length fractionation.
This note adds the first explicit residual scaffold with phase-density and
phase-fraction variables.

## Residual Variables

For a phase diagnostic and aggregate density `rho_a`, the phase state uses:

```text
n_l = rho_a p_l
mu_l = log(n_l) + beta J - log_factor_l
pressure = rho_a
molecule_density = rho_a sum_l l p_l
```

For the Chapter 5 Onsager branch:

```text
log_factor_l = d rho H_excl^2 + log Z_l[H]
```

The stationarity check is:

```text
mu_l + beta lambda_1 l = constant
```

The two-phase residual records:

```text
mu_l^N - mu_l^I
pressure_N - pressure_I
(1 - phi_N) rho_m^I + phi_N rho_m^N - rho_m,total
phase-fraction admissibility
low-order projection of mu_l^N - mu_l^I
```

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_coexistence_residual.py
```

## Current Output

Using the first above-critical point, `d_rho = 4.56936668591`, aggregate density
`2`, and nematic phase fraction `0.35`:

```text
iso_stationarity_residual=3.99680288865e-15
nem_stationarity_residual=5.3290705182e-15
pressure_residual=0
global_molecule_residual=0
phase_fraction_residual=0
max_chemical_potential_residual=0.0079400187099
projection_coefficients=-1.36779292929e-12,-0.000661668225711
projection_max_reconstruction_residual=4.09741685026e-15
```

The length-resolved chemical-potential mismatch is almost exactly affine in
length:

```text
delta mu_l ~= -0.000661668225711 l
```

## Interpretation

This is not a binodal solve. It is the first explicit finite residual surface
for the thesis's I-N coexistence problem.

The useful outcome is structural:

```text
pressure target: explicit
global molecule conservation: explicit
phase fraction: explicit
chemical-potential mismatch: explicit
low-order projection target: explicit
```

For this constructed pressure/global-conservation match, the remaining mismatch
is essentially the linear-in-length target. That means the next root problem can
start with low-order variables rather than all length bins independently.

## Next Step

Promote the residual scaffold into a small root problem. Candidate variables:

```text
isotropic aggregate density
nematic aggregate density
nematic phase fraction
one branch/control parameter such as d rho or a shared lambda-like shift
```

Targets should include pressure equality, global conservation, and the constant
and linear coefficients of the chemical-potential residual.
