# Chapter 5 Molecular Quadratic Pressure Response

## Question

The linear molecular excess term

```text
beta f_mol = k rho_molecule
```

closes the length-resolved chemical-potential residual, but its pressure
contribution is zero. A binodal selector needs a thermodynamically consistent
term that also changes pressure.

## Minimal Extension

Add a density-dependent molecular excess:

```text
beta f_mol =
  k rho_molecule
  + 1/2 q rho_molecule^2
```

where

```text
rho_molecule = sum_l l rho_l.
```

The length-resolved chemical potential is

```text
beta mu_l,mol =
  (k + q rho_molecule) l.
```

The pressure contribution is no longer zero:

```text
beta Pi_mol =
  rho_molecule (k + q rho_molecule)
  - k rho_molecule
  - 1/2 q rho_molecule^2
  = 1/2 q rho_molecule^2.
```

## Consequence

At the tested equal-density Chapter 5 branch, choose

```text
k_N = k_target - q_N rho_molecule,N.
```

Then the length-resolved chemical-potential residual remains closed, while

```text
Pi_N - Pi_I = 1/2 q_N rho_molecule,N^2
```

becomes a nonzero pressure signal. This gives the next density/fraction root a
real pressure equation to solve instead of the previous phase-fraction
continuum.

## Boundary

This still does not determine the physical value of `q_N`. It identifies the
minimal thermodynamic structure needed for solvent, salt, counterion, or
crowding effects to select a coexistence density/fraction rather than only
closing chemical potentials.
