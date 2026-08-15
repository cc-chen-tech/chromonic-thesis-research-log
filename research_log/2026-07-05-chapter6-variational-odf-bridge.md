# Chapter 6 Variational ODF Bridge

## Question

The length-dependent Chapter 6 ledger gives the prescribed-ODF free energy.
The next missing step is its variational derivative. This is the bridge back to
the Chapter 5 self-consistent Onsager field equation.

## Functional Derivative

For

```text
F_orient = sum_l rho_l int f_l log f_l
F_excl   = D sum_lm rho_l rho_m L_l L_m int int f_l f_m |sin gamma|
```

the normalized-ODF Euler field for length `l` is, up to an additive gauge
constant,

```text
E_l(mu) = log f_l(mu)
       + 2 D L_l sum_m rho_m L_m K[f_m](mu)
```

where

```text
K[f_m](mu) = int <|sin gamma|>_phi f_m(nu) dnu
```

The implemented diagnostic returns `excluded_fields`, `euler_fields`, gauge
constants, and gauge-adjusted stationarity residuals.

## Verification

The regression test perturbs one length-specific ODF by a zero-mass `P2`
direction and checks

```text
dF/depsilon =
rho_l int h_l(mu) E_l(mu) dmu
```

against a centered finite difference of the full Chapter 6 ledger.

## Scan

Command:

```bash
PYTHONPATH=src python3 scripts/scan_chapter6_polydisperse_orientation_entropy.py
```

For the prescribed length-dependent ODF example:

```text
max_stationarity_residual=6.09207465797
gauge_constants=0.233030925411,0.811000727972,2.16927561532
excluded_field_ranges=
  0.148690623215,0.238649708414
  0.29738124643,0.477299416828
  0.59476249286,0.954598833657
```

The residual is intentionally nonzero because the scanned ODFs were prescribed,
not solved. The field ranges scale with length, matching the Chapter 5
structure in which longer aggregates feel a stronger excluded-volume field.

## Boundary

This completes the variational bridge at the diagnostic level. The next step
is to solve

```text
f_l(mu) proportional to exp[-2 D L_l sum_m rho_m L_m K[f_m](mu)]
```

under the Chapter 5 length distribution and coexistence constraints.
