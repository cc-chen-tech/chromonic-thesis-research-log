# Chapter 5 Fixed-ODF Parent-Binodal Nontrivial Attempt

## Question

The fixed-ODF parent-binodal solver passes identical-phase tests. The next
question is whether it can solve a nontrivial isotropic/nematic pair when the
ODFs are held fixed from the existing Chapter 5 branch diagnostics.

This is deliberately not the final physical binodal. It is a diagnostic to
separate solver mechanics from the missing ODF-stationarity coupling.

## Setup

Script:

```text
scripts/scan_chapter5_parent_binodal_fixed_odf_attempt.py
```

Parameters:

```text
beta = 1
stacking_energy = 1.4
lmax = 12
grid = 24 Gauss-Legendre points
d_rho = 4.56936668591
initial aggregate densities: rho_I = 1.9, rho_N = 2.1
initial nematic fraction = 0.37
parent rho_l = (1 - v) rho_l^I + v rho_l^N
```

The solver varies:

```text
log rho_l^I
log rho_l^N
phase-fraction logit
```

while keeping the isotropic and nematic ODF diagnostics fixed.

## Result

```text
converged = False
iterations = 5
residual_norm_history =
  0.200000000000
  0.009979552869
  0.009158234311
  0.009144244292
  0.009138704815
  0.009135889436

max_abs_residual = 0.009135889436
max_chemical_potential_residual = 2.6209789894e-10
pressure_residual = -0.001222081361
max_lever_rule_residual = 0.009135889436
nematic_fraction = 0.99695023804
isotropic_mean_length = 1.06559211594
nematic_mean_length = 1.06840459975
fractionation_ratio = 1.00263936244
max_stationarity_residual = 0.610456986802
```

## Interpretation

The fixed-ODF solver successfully removes the length-resolved chemical
potential mismatch:

```text
max_l |mu_l^I - mu_l^N| ~ 2.6e-10
```

but it does not find an interior parent-binodal solution. The phase fraction
runs close to the nematic boundary, the lever-rule residual remains at about
`9.1e-3`, and the ODF stationarity diagnostic remains large.

This means the present fixed-ODF problem can solve a chemical-potential
matching subproblem, but it cannot be used as a physical I-N coexistence
claim. The missing variables are not cosmetic: the nematic modal ODF
stationarity and/or a physical solvent/counterion/crowding state must be
included in the same root.

## Next Step

The next Chapter 5 root should extend the residual vector to include:

```text
log rho_l^I
log rho_l^N
phase-fraction logit
nematic modal coefficients
```

and append the modal ODF stationarity residuals to the current
chemical-potential, pressure, and lever-rule blocks.
