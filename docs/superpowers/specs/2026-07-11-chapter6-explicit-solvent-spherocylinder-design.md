# Chapter 6 Explicit-Solvent Spherocylinder Closure Design

## Objective

Close the next thesis problem after the Chapter 5 WLC binodal:

1. replace the Chapter 6 parallel, monodisperse lattice count by a controlled
   arbitrary-polar-orientation hard-body free-energy functional;
2. put Onsager exclusion, Maier-Saupe attraction, stacking, length mixing, and
   orientational entropy in one derivative-consistent ledger;
3. include solvent concentration through an explicit hard-sphere species,
   rather than an osmotic offset or fitted molecular channel;
4. solve annealed length distributions and I-N coexistence at fixed solvent
   chemical potential.

The first implementation is the exact second-virial theory for the chosen hard
spherocylinder/hard-sphere model.  A scaled-particle or free-volume correction
is a later finite-packing extension, not part of this baseline.

## Evidence and model choice

Chapter 6 derives `g(L)=2L-1` only after assuming monodisperse cylinders all
parallel to the lattice `z` direction (PDF pages 145-153).  The thesis future
work section then writes the Onsager functional with `f(theta)` and asks how to
incorporate it (PDF pages 249-251).  It does not derive the substitution

```text
g(L) -> 2L-1 + <V_excl>/v_cell.
```

That effective-cell substitution is useful as a diagnostic interpolation, but
it is not adopted as the main theory because the positional lattice entropy
and the Onsager pair entropy do not demonstrably come from one partition
function.

The selected baseline follows the modern hard-particle route:

- Hvozd, Patsahan, and Holovko (2019) derive free energy, pressure, chemical
  potentials, and the ODF equation for hard-sphere/hard-spherocylinder
  mixtures, then add SPT/CS/PL corrections only at finite packing:
  https://arxiv.org/abs/1902.03490
- Opdam et al. (2022) show that a mixture-level free-volume treatment which
  includes all cross excluded volumes is materially more accurate than adding
  a one-way free-volume correction:
  https://doi.org/10.1039/D2CP00477A
- Shmotolokha et al. (2025) review how multicomponent SPT free volumes generate
  chemical potentials and total pressure from one equation of state:
  https://arxiv.org/abs/2506.23922

These works support a single Helmholtz functional followed by variational and
density derivatives.  They do not support an independent pressure offset.

## Scope and symmetry

The thesis writes a homogeneous apolar ODF `f(theta)`.  This design therefore
solves arbitrary polar orientations in a homogeneous uniaxial phase, not only
perfectly aligned cylinders.  The ODF is represented on `mu=cos(theta)` in
`[0,1]` with even Legendre modes.  Biaxial or spatially varying `Y_lm` fields
are outside this subproject and must not be claimed.

Each aggregate of length index `l` is modeled as a hard spherocylinder with
cylindrical length

```text
L_l = l L_0
```

and common diameter `D`.  Solvent molecules are hard spheres of diameter
`D_s`.  Spherocylinders are used because their full pair excluded volumes are
analytic and retain the nonzero aligned end-cap contribution omitted by the
slender-rod kernel.

## Exact pair geometry

For rod lengths `L_l,L_m` and relative angle `gamma`, use

```text
E_lm(gamma) = C_lm + 2 D L_l L_m |sin(gamma)|,
C_lm = pi D^2 (L_l+L_m) + 4 pi D^3/3.
```

The rod-solvent excluded volume is the Minkowski-sum spherocylinder

```text
E_ls = pi (D+D_s)^2 L_l/4 + pi (D+D_s)^3/6.
```

The solvent-solvent excluded volume is

```text
E_ss = 4 pi D_s^3/3.
```

Required geometry limits:

- `D_s -> 0` gives insertion of a point center into the rod body;
- `L_l -> 0,D=D_s` gives the identical hard-sphere excluded volume;
- `D/L_0 -> 0` leaves the thesis/Onsager angular kernel;
- perfect rod alignment removes only the angular term, not the end-cap term.

## Unified Helmholtz free energy

Let `rho_l` be aggregate number densities, `rho_s` the solvent density, and
`f_l(mu)` normalized ODFs.  Define

```text
S_l = integral f_l P_2 dmu,
M = sum_l rho_l L_l S_l,
A_lm = double-integral f_l f_m |sin(gamma)| dOmega dOmega'.
```

The dimensionless free-energy density is

```text
beta f = f_stack + f_mix + f_orient + f_rr + f_rs + f_ss + f_MS,

f_stack = beta J sum_l rho_l,
f_mix = sum_l rho_l(log rho_l-1) + rho_s(log rho_s-1),
f_orient = sum_l rho_l integral f_l log f_l dmu,
f_rr = 1/2 sum_lm rho_l rho_m [C_lm+2D L_l L_m A_lm],
f_rs = rho_s sum_l rho_l E_ls,
f_ss = 1/2 rho_s^2 E_ss,
f_MS = -1/2 U M^2.
```

Every term belongs to this one ledger.  No `k_N`, molecular excess
coefficient, osmotic offset, or externally assigned pressure shift is allowed.

## ODF Euler equation and finite modal closure

The orientation-independent pair terms do not enter the ODF equation.  Define

```text
Psi_bar(mu) = 2 D sum_m rho_m L_m
              (K[f_m](mu)-kappa_0) - U M P_2(mu).
```

Stationarity gives

```text
f_l(mu) = exp[-L_l Psi_bar(mu)] / Q_l,
Q_l = integral exp[-L_l Psi_bar(mu)] dmu.
```

The subtracted `kappa_0=pi/4` is an orientation-independent gauge: it does not
change an ODF but it must be restored in the physical monomer chemical
potential.  Thus all length-dependent ODFs are generated by one common field.
Expand `Psi_bar` in nonconstant even Legendre modes and solve its residual with
damped Newton.  This is a finite-dimensional closure, not a separate ansatz
for each length.

## Annealed mass action and explicit solvent

The stationary aggregate chemical potentials are

```text
beta mu_l = log rho_l + beta J - log Q_l
            +2D L_l kappa_0 L_0 rho_mol
            +sum_m rho_m C_lm + rho_s E_ls.
```

Annealed equilibrium polymerization imposes one monomer multiplier:

```text
beta mu_l = l lambda.
```

Therefore

```text
log rho_l = l lambda-beta J+log Q_l
            -2D L_l kappa_0 L_0 rho_mol
            -sum_m rho_m C_lm-rho_s E_ls.
```

The solvent chemical potential is

```text
beta mu_s = log rho_s + rho_s E_ss + sum_l rho_l E_ls.
```

At fixed total molecular density `rho_mol=sum_l l rho_l` and solvent reservoir
chemical potential `mu_s^R`, one phase is closed by:

```text
field self-consistency,
sum_l l rho_l-rho_mol = 0,
mu_s-mu_s^R = 0.
```

Unknowns are the nonconstant field modes, `lambda`, and `log rho_s`.

## Pressure, coexistence, and phase proportions

Pressure is always evaluated by the Legendre transform

```text
beta Pi = sum_l rho_l beta mu_l + rho_s beta mu_s - beta f.
```

For this second-virial ledger it also equals

```text
beta Pi = sum_l rho_l + rho_s + f_rr + f_rs + f_ss + f_MS.
```

Stacking and orientational ideal terms are pressure-neutral after the Legendre
transform.  At fixed solvent reservoir chemical potential, coexistence requires

```text
lambda_I = lambda_N,
Pi_I = Pi_N.
```

Solvent chemical-potential equality is already enforced phase by phase.  The
two phases may have different `rho_s`, which is the predicted solvent
partitioning.  Molecular and solvent lever rules recover phase proportions for
a specified closed parent composition.

## Infinite-length diagnostic

Define the effective monomer chemical potential by removing every
length-linear orientation-independent contribution:

```text
lambda_eff = lambda
             -2D kappa_0 L_0^2 rho_mol
             -pi D^2 L_0 rho_agg
             -rho_s pi(D+D_s)^2 L_0/4.
```

For the finite-modal rigid field,

```text
lim_(l->infinity) log Q_l/l = -min_mu Psi_bar(mu).
```

The large-`l` mass exponent is

```text
tau = lambda_eff-min(Psi_bar).
```

The finite-cutoff length distribution is admissible only if `tau<0`.  Report
`tau`, terminal molecular weight, and length-cutoff changes separately from
the finite nonlinear residual.

## Implementation boundaries

Create a new theory-only module rather than modifying or committing the
existing 6430-line `chapter6_entropy.py` prototype.  The new module may reuse
`AngularGrid`, analytic Onsager eigenvalues, and the damped-Newton conventions
from `chapter5_wlc.py`, but it must not import the effective-cell, offset, or
target-fitting diagnostics.

Planned artifacts:

```text
src/chromonic/chapter6_spherocylinder.py
tests/test_chapter6_spherocylinder.py
scripts/check_chapter6_spherocylinder_binodal.py
research_log/2026-07-11-chapter6-spherocylinder-binodal.md
```

## Verification gates

1. Analytic pair volumes pass sphere, point-solvent, aligned, and slender limits.
2. ODF field derivatives match finite differences of the full free energy.
3. Density derivatives match all rod and solvent chemical potentials.
4. Pressure matches the Legendre transform and the homogeneous virial identity.
5. `U=0,rho_s=0,D/L_0 -> 0` approaches the rigid Onsager binodal.
6. `D_s=0,rho_s=0` reproduces the no-solvent branch without an offset.
7. Coexisting phases close `lambda`, solvent chemical potential, and pressure.
8. Length, modal, and quadrature refinement are reported independently.
9. The reproduction script maps solvent reservoir activity to solvent
   partitioning, binodal densities, order, and mean lengths.

## Claim boundary

Passing these gates closes a homogeneous uniaxial, explicit-solvent,
second-virial spherocylinder version of the Chapter 6 and unified-free-energy
problem.  It does not prove finite-packing accuracy, biaxial/spatial order,
electrostatic screening, or a microscopic value of `J` or `U`.  Those require
SPT/FVT, full `Y_lm`/spatial fields, and electrostatic/counterion extensions
derived from this same ledger.
