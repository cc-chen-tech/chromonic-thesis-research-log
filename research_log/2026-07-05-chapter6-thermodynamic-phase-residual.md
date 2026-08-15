# Chapter 6 Thermodynamic Phase Residual

## Question

After solving the Chapter 6 length-dependent cylinder ODFs, the next missing
piece is not another ODF update. A coexistence calculation needs the same
free-energy ledger to produce length-resolved chemical potentials and osmotic
pressure:

```text
F[f_l, rho_l] -> mu_l, Pi.
```

## Fixed-ODF Thermodynamics

For the length-dependent Chapter 6 ledger

```text
F = sum_l rho_l(log rho_l - 1)
  + sum_l rho_l int f_l log f_l
  + D sum_lm rho_l rho_m L_l L_m B_lm[f_l, f_m],
```

the fixed-ODF density derivative is

```text
mu_l = log rho_l + int f_l log f_l
     + D L_l sum_m rho_m L_m (B_lm + B_ml).
```

At a converged ODF fixed point this is also the envelope derivative of the
minimized orientational free energy. The osmotic pressure is computed by the
Legendre transform

```text
Pi = sum_l rho_l mu_l - F.
```

The current implementation verifies `mu_l` by finite difference at fixed ODF
and verifies `Pi = Pi_ideal + Pi_excluded`.

## Candidate Two-Phase Residual

Command:

```bash
PYTHONPATH=src python3 scripts/scan_chapter6_polydisperse_orientation_entropy.py
```

Using `rho_I = (0.45, 0.25, 0.1)` and a more long-chain-weighted candidate
state `rho_N = (0.32, 0.22, 0.14)`, both ODF solves converge. The resulting
thermodynamic residual is

```text
isotropic_pressure=0.943138731484
candidate_nematic_pressure=0.816847695878
pressure_residual=-0.126291035606
chemical_potential_residuals=-0.345638973192,-0.137258143953,0.317622691734
max_chemical_potential_residual=0.345638973192
isotropic_mean_length=1.6875
candidate_nematic_mean_length=1.94117647059
fractionation_ratio=1.15032679739
```

So the candidate distribution has the expected direction of length
fractionation, but it is not a coexistence solution: pressure equality and
length-resolved chemical-potential equality are still far from closed.

## Boundary

This is the first Chapter 6 bridge from arbitrary-orientation cylinder entropy
to a true I-N residual target. The next step is a root problem over the
candidate phase densities, and eventually over the phase fraction or cloud /
shadow variables, instead of manually choosing `rho_N`.
