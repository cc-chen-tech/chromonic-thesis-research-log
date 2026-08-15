# Chapter 5 Combined Modal-Binodal Nontrivial Attempt

## Question

The fixed-ODF parent-binodal attempt failed by collapsing toward the phase
fraction boundary while leaving a large ODF-stationarity residual. The combined
solver now includes nematic modal stationarity in the same residual vector. The
question is whether simultaneous modal relaxation fixes the nontrivial I-N
attempt.

## Setup

Script:

```text
scripts/scan_chapter5_parent_binodal_modal_attempt.py
```

Parameters match the fixed-ODF attempt:

```text
beta = 1
stacking_energy = 1.4
lmax = 12
grid = 24 Gauss-Legendre points
d_rho = 4.56936668591
initial aggregate densities: rho_I = 1.9, rho_N = 2.1
initial nematic fraction = 0.37
parent rho_l = (1 - v) rho_l^I + v rho_l^N
modal cutoff = P0, P2, P4, P6
```

The solver varies:

```text
log rho_l^I
log rho_l^N
phase-fraction logit
nematic modal coefficients
nematic beta lambda_1
```

## Result

```text
converged = False
iterations = 5
residual_norm_history =
  0.200000000000
  0.009979550325
  0.009158231907
  0.009144241839
  0.009138702305
  0.009135886879

max_abs_residual = 0.009135886879
max_chemical_potential_residual = 1.85409021469e-10
pressure_residual = -0.001222081363
max_lever_rule_residual = 0.009135886879
nematic_fraction = 0.996950176578
modal_residual = 6.48370246381e-14
isotropic_mean_length = 1.06559211600
nematic_mean_length = 1.06840460093
fractionation_ratio = 1.00263936349
```

## Interpretation

Adding modal stationarity does not rescue this nontrivial branch attempt. The
modal residual is essentially zero, so the remaining failure is not caused by
holding the nematic ODF away from its Chapter 5 self-consistent solution.

The solver again matches length-resolved chemical potentials but collapses
toward the nematic phase-fraction boundary and leaves a lever-rule residual of
about `9.1e-3`. This shifts the diagnosis:

```text
old diagnosis: fixed ODF may be the blocker
new diagnosis: even with modal stationarity, this free-energy/parent setup does
               not produce an interior I-N binodal
```

The next physical closure must therefore change the thermodynamics, not merely
the ODF solve. Candidate directions are the already identified molecular /
osmotic channels, solvent/counterion/crowding state variables, or a different
parent/cloud-shadow continuation strategy.

## Boundary

This is a calibrated negative result, not a final no-go theorem. It uses one
branch point, one parent construction, and a `P0+P2+P4+P6` modal cutoff. A
publishable binodal claim still needs continuation, cutoff checks, and a
physical solvent/counterion/crowding or unified free-energy term.
