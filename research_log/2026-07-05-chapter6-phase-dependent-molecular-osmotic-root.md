# Chapter 6 Phase-Dependent Molecular/Osmotic Root

## Question

The Chapter 6 hard-cylinder, Maier-Saupe, and Parsons-Lee cloud/shadow roots all
closed to identical cloud and shadow length composition. The next mechanism test
is whether a phase-dependent molecular free-energy shift plus an osmotic offset
can break that degeneracy inside the same Chapter 6 thermodynamic interface.

## Coupling

The implemented phase-state terms are

```text
F_mol = k_alpha sum_l rho_l L_l
F_omega = omega_alpha.
```

At fixed ODF they contribute

```text
mu_l,mol = k_alpha L_l
Pi_mol = 0

mu_l,omega = 0
Pi_omega = -omega_alpha.
```

This split is deliberate: the molecular term changes length-resolved chemical
potentials, while the osmotic offset changes pressure without changing
`mu_l`. That is the same thermodynamic structure that the Chapter 5 residual
scans identified as necessary.

## Numerical Check

Command:

```bash
PYTHONPATH=src python3 scripts/scan_chapter6_polydisperse_orientation_entropy.py
```

Using the reduced diagnostic grid with

```text
k_N = -0.10
omega_N = 0.03
```

the fixed-parent cloud/shadow root gives

```text
converged=True
iterations=9
max_abs_residual=9.14823772291e-14
isotropic_cloud_densities=0.0899351415032,0.0499639675018,0.0199855870007
nematic_shadow_densities=0.0984163181467,0.0598318318664,0.0286594382591
pressure_residual=7.28306304154e-14
chemical_potential_residuals=2.22044604925e-14,4.61852778244e-14,9.14823772291e-14
nematic_molecular_excess_free_energy=-0.0332717734916
nematic_osmotic_offset_pressure=-0.03
fractionation_ratio=1.05488528828
```

## Interpretation

This is the first Chapter 6 cloud/shadow calculation in this branch that closes
to a nontrivial length-fractionating shadow. It also explains why the previous
mechanisms failed:

```text
orientation order or uniform excluded-volume rescaling alone
    -> identical cloud/shadow length composition

phase-dependent molecular + osmotic free-energy response
    -> nontrivial length-resolved chemical-potential balance
       and pressure balance
```

## Boundary

This is still a calibrated mechanism, not a microscopic derivation. The next
step is to derive `k_N` and `omega_N` from solvent, counterion, crowding,
screening, or effective-stacking physics, then scan whether the nontrivial
cloud/shadow root persists under grid, length-cutoff, and parameter refinement.
