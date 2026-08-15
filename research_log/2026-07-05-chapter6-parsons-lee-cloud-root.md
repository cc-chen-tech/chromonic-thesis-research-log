# Chapter 6 Parsons-Lee Cloud Root

## Question

The hard-cylinder Chapter 6 cloud/shadow root and the Maier-Saupe extension both
closed to identical cloud and shadow compositions. The next finite-density test
is whether a Parsons-Lee scaled excluded-volume term can break that degeneracy
inside the same `F -> ODF -> mu_l, Pi -> root` interface.

## Coupling

The implemented scaffold uses

```text
phi = a sum_l rho_l L_l
G(phi) = (1 - 3 phi / 4) / (1 - phi)^2
F_excl = G(phi) D sum_lm rho_l rho_m L_l L_m B_lm[f_l, f_m].
```

The ODF Euler field uses the scaled excluded-volume coefficient `G(phi)`. The
fixed-ODF chemical potential includes both the direct scaled Onsager derivative
and the density derivative of the Parsons-Lee prefactor:

```text
mu_l,excl = G(phi) dF_base/d rho_l
          + F_base G'(phi) a L_l.
```

The regression test verifies the excluded-volume scaling and the full
fixed-ODF derivative by finite difference.

## Numerical Check

Command:

```bash
PYTHONPATH=src python3 scripts/scan_chapter6_polydisperse_orientation_entropy.py
```

For `a = 0.2` on the reduced Parsons-Lee diagnostic grid, the cloud/shadow root
gives

```text
converged=True
iterations=4
max_abs_residual=8.14195377785e-11
isotropic_cloud_densities=0.366310088304,0.203505604613,0.0814022418453
nematic_shadow_densities=0.366310088308,0.203505604617,0.0814022418486
isotropic_packing_fraction=0.219786052982
shadow_packing_fraction=0.219786052987
fractionation_ratio=1.00000000001
```

## Interpretation

The Parsons-Lee correction changes the selected common density and packing
fraction, but it still closes to identical length composition in this scaffold.
So simple finite-density rescaling of the hard-cylinder excluded volume is not
enough to produce the missing nontrivial I-N length fractionation.

## Boundary

The remaining mechanism must be phase-dependent or reservoir-dependent in a way
that changes length-resolved thermodynamics between the cloud and shadow:
effective stacking shifts, solvent/counterion/crowding free energy, screened
diameter changes, or a combined finite-density plus external-reservoir model.
