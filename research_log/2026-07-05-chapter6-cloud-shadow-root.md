# Chapter 6 Cloud/Shadow Root

## Question

The Chapter 6 arbitrary-orientation cylinder ledger now provides

```text
F[f_l, rho_l] -> mu_l, Pi.
```

The next test is whether this ledger can close a cloud/shadow coexistence
problem rather than only evaluate a manually chosen candidate state.

## Root Variables

The implemented root fixes the isotropic parent composition and solves for

```text
rho_cloud,I
rho_shadow,N,l
```

in log-density variables. For `N_l` length bins this gives `N_l + 1` unknowns.
The residual vector is

```text
Pi_N - Pi_I
mu_N,l - mu_I,l  for every l.
```

Each residual evaluation first solves the converged Chapter 6 ODFs for the
current isotropic and shadow densities, then computes `mu_l` and `Pi` from the
same free-energy ledger.

## Numerical Check

Command:

```bash
PYTHONPATH=src python3 scripts/scan_chapter6_polydisperse_orientation_entropy.py
```

Starting from the manually chosen long-chain-enriched candidate shadow
`(0.32, 0.22, 0.14)`, the root converges in four iterations:

```text
converged=True
iterations=4
max_abs_residual=2.34123831433e-12
isotropic_cloud_densities=0.356915191878,0.19828621771,0.0793144870841
nematic_shadow_densities=0.356915191879,0.19828621771,0.0793144870842
pressure_residual=6.27276008913e-13
chemical_potential_residuals=5.85420600885e-13,1.17017506795e-12,2.34123831433e-12
fractionation_ratio=1
```

## Interpretation

This is a useful negative result. The Chapter 6 hard-cylinder entropy can now
be used in a real cloud/shadow residual, but for this low-density/small-diameter
test it closes only the trivial identical-phase solution. It therefore does
not by itself explain nontrivial length fractionation or an I-N binodal.

## Boundary

The next theoretical step is to add the missing physics to the same
cloud/shadow interface: stronger excluded-volume density, Parsons-Lee/scaled
particle corrections, Maier-Saupe attraction, stacking shifts, or solvent /
counterion / crowding free-energy terms. The root itself is now available; the
remaining issue is the physical free-energy content.
