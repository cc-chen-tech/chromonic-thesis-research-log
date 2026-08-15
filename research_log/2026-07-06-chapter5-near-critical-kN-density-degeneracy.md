# Chapter 5 Near-Critical k_N Density Degeneracy

## Question

The near-critical replay showed that a nematic molecular excess

```text
F_missing,N = k_N sum_l l rho_l^N
```

closes the remaining length-resolved chemical-potential residual while leaving
pressure unchanged. This note checks the next possible shortcut:

```text
Can that same pressure-neutral k_N channel select a nontrivial cloud density
ratio rho_N / rho_I?
```

If the answer were yes, the near-critical cloud problem could be reduced to a
small density scan. If the answer is no, the true binodal still needs an
additional finite-density, osmotic, solvent, or counterion contribution.

## Implementation

Added:

```text
diagnose_chapter5_near_critical_kN_density_degeneracy(...)
```

The diagnostic:

1. reuses the near-critical `k_N` replay at cloud limit `phi_N = 0`;
2. scans trial density ratios `rho_N / rho_I = 0.98, 1.0, 1.02`;
3. evaluates the same Chapter 5 low-order coexistence ledger at each ratio;
4. checks whether pressure equality picks a nontrivial root.

The total molecule density is held at the isotropic cloud value, so the scan
isolates the effect of changing the shadow nematic aggregate density.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_near_critical_kN_density_degeneracy.py
```

## Output

```text
chapter5_near_critical_kN_density_degeneracy
source_max_replayed_mu_residual=2.30429009207e-11
max_unit_density_residual=2.30325926681e-11
max_pressure_linearity_error=4.4408920985e-15
max_global_molecule_residual=0

reduced_distance  density_ratio  pressure_residual  mu_constant_residual  mu_linear_residual  max_residual
0.002             0.98          -0.04              -0.0202027073406     -2.78583055848e-16  0.04
0.002             1             -3.5527136788e-15  -2.30325926681e-11   -1.055876443e-16    2.30325926681e-11
0.002             1.02           0.04               0.0198026272731     -3.85208871471e-16  0.04
0.005             0.98          -0.04              -0.0202027073181      4.74577329652e-17  0.04
0.005             1              0                 -5.5403493241e-13     1.304317959e-16    5.5403493241e-13
0.005             1.02           0.04               0.0198026272956     -9.36827975418e-17  0.04
0.01              0.98          -0.04              -0.0202027073176      4.09862239245e-17  0.04
0.01              1              0                 -8.07434927e-14      -4.658278425e-17    8.07434927e-14
0.01              1.02           0.04               0.0198026272961      2.7611771907e-16   0.04
0.02              0.98          -0.04              -0.0202027073222      1.30662849203e-16  0.04
0.02              1             -1.7763568394e-15  -4.66899246538e-12   -9.31655685e-17    4.66899246538e-12
0.02              1.02           0.04               0.0198026272915     -9.36827975418e-17  0.04
```

## Interpretation

The result is deliberately negative.

At `rho_N / rho_I = 1`, the replayed state closes the residual to
`2.31e-11` scale. Moving the shadow nematic density by `+-2%` creates pressure
residuals of exactly `+-0.04`, with linearity error only `4.44e-15`.

Therefore the pressure root is pinned at:

```text
rho_N / rho_I = 1.
```

The near-critical `k_N` correction is the right channel for the length-linear
chemical-potential gap, but it is pressure-neutral and cannot generate a real
I-N density split by itself.

## Consequence

The Chapter 5 cloud/binodal problem now has a sharper closure requirement:

```text
mu_l equality: handled near threshold by k_N l
pressure equality with rho_N != rho_I: needs an additional pressure-active term
lever rule / parent distribution: still requires the full binodal residual
```

The next theoretical step should not be another density-only scan. It should
derive a pressure-active contribution from one of:

- finite-density excluded-volume correction;
- osmotic reservoir / solvent grand-potential term;
- counterion/salt term coupled to aggregation length;
- Parsons-Lee-like density rescaling, if it can be tied back to the Chapter 5
  free-energy derivative rather than used as a fit parameter.
