# Chapter 6 Explicit-Solvent WLC Design

## Objective

Combine the Chapter 5 finite-persistence WLC regularization with the Chapter 6
explicit-solvent spherocylinder Helmholtz ledger.  The resulting model must
retain arbitrary polar segment orientations, annealed aggregation, Onsager
exclusion, optional Maier-Saupe attraction, hard-sphere solvent partitioning,
and derivative-consistent pressure.

The decisive question is whether finite persistence makes the annealed
nematic tail normalizable after explicit solvent equilibrium is imposed.

## Existing results and remaining gap

The tracked `chapter6_spherocylinder.py` already provides a homogeneous
uniaxial arbitrary-polar ODF, exact rigid-spherocylinder/hard-sphere second
virial geometry, one Helmholtz ledger, solvent partitioning, and finite-cutoff
I-N roots.  Its rigid annealed nematic tail has

```text
tau=mu_eff-min(Psi)>0,
```

so mean length follows the cutoff and no infinite-length phase exists.

Chapter 5 replaces the rigid Boltzmann ODF by a WLC propagator and produces a
normalizable finite-persistence tail.  The missing bridge is to carry that
propagator into the explicit-solvent Helmholtz theory without adding offsets
or fitted molecular channels.

## Geometry and approximation order

An aggregate is a wormlike tube with contour length

```text
L_l=l L_0,
```

diameter `D`, and persistence length `l_p` measured in monomer contour units.
The leading angular excluded volume is the exact slender-chain segment-pair
term

```text
F_ang=D L_0^2 rho_mol^2
      double-integral f_seg(Omega)f_seg(Omega')|sin gamma|.
```

The orientation-independent spherocylinder terms are retained:

```text
C_lm=pi D^2(L_l+L_m)+4pi D^3/3,
E_ls=pi(D+D_s)^2L_l/4+pi(D+D_s)^3/6,
E_ss=4pi D_s^3/3.
```

For a bent tube these end and curvature corrections are a thin-tube
approximation, while the leading `D L_l L_m` angular term is the controlled
slender-chain contribution.  No finite-packing SPT claim is made.

## WLC common field

Use the orthonormal even-Legendre basis from Chapter 5.  For aggregate length
`l`, the WLC generator is

```text
A=(1/(2l_p))nabla_u^2-Wbar(Omega),
Qbar_l=<1|exp(lA)|1>.
```

Let `c_k` be the total segment ODF modes and `S=c_2/sqrt(5)`.  The nonconstant
field coefficients satisfy

```text
w_k=2D L_0^2 rho_mol kappa_k c_k
    -delta_(k,2) U L_0^2 rho_mol S/sqrt(5).        (1)
```

The first term is Onsager exclusion and the second is Maier-Saupe attraction.
All aggregate lengths share this one segment field; their segment ODFs differ
because their WLC propagators have different contour times.

## Annealed mass action and solvent equation

Use `mu_eff` as the monomer multiplier after removing every length-linear,
orientation-independent contribution.  Then

```text
log rho_l=l mu_eff+log Qbar_l-C,                   (2)

C=beta J+pi D^2 L_0 rho_mol
  +(4pi D^3/3)rho_agg+rho_s pi(D+D_s)^3/6.
```

The physical monomer chemical potential is

```text
mu=mu_eff
   +2D kappa_0 L_0^2 rho_mol
   +pi D^2 L_0 rho_agg
   +rho_s pi(D+D_s)^2 L_0/4.                       (3)
```

The explicit solvent equation is unchanged:

```text
mu_s=log rho_s+rho_s E_ss+sum_l rho_l E_ls=mu_s^R. (4)
```

At prescribed molecular density, one phase solves equation (1), molecular
mass, aggregate count, and equation (4).  Unknowns are the nonconstant field
modes, `mu_eff`, `log rho_agg`, and `log rho_s`.

## One on-shell Helmholtz ledger

Define

```text
U_0=D L_0^2 rho_mol^2 kappa_0,
U_an=D L_0^2 rho_mol^2 sum_(k>=2) kappa_k c_k^2,
U_MS=-1/2 U(L_0 rho_mol S)^2.
```

At field stationarity, WLC conformational entropy plus the nonconstant
quadratic interactions reduces to

```text
F_WLC=-sum_l rho_l log Qbar_l+U_0-U_an-U_MS.       (5)
```

The complete dimensionless Helmholtz density is

```text
F=sum_l rho_l(log rho_l-1+beta J)
  +rho_s(log rho_s-1)
  -sum_l rho_l log Qbar_l+U_0-U_an-U_MS
  +1/2 sum_lm rho_l rho_m C_lm
  +rho_s sum_l rho_l E_ls
  +1/2 rho_s^2 E_ss.                               (6)
```

At a field root, aggregate chemical potentials are

```text
mu_l=log rho_l+beta J-log Qbar_l
     +2D kappa_0 L_0^2 rho_mol l
     +sum_m rho_m C_lm+rho_s E_ls,                 (7)
```

and equation (7) must equal `l mu`.  Pressure is the Legendre transform and
must independently equal ideal pressure plus every quadratic interaction,
including the signed Maier-Saupe term.

## Tail and coexistence

Let `zeta_max` be the dominant WLC generator eigenvalue.  Equation (2) gives

```text
tau=mu_eff+zeta_max.                               (8)
```

Normalizability requires `tau<0`.

At fixed solvent reservoir chemical potential, I-N coexistence requires

```text
mu_I=mu_N,
Pi_I=Pi_N,
mu_s,I=mu_s,N=mu_s^R.                              (9)
```

Molecular and solvent lever rules then recover closed-parent phase fractions.

## Implementation boundaries

Create a new module:

```text
src/chromonic/chapter6_wlc_solvent.py
tests/test_chapter6_wlc_solvent.py
scripts/check_chapter6_wlc_solvent_binodal.py
research_log/2026-07-13-chapter6-wlc-solvent-binodal.md
```

Reuse only the tracked `chapter5_wlc` propagator/basis and the tracked
`chapter6_spherocylinder` geometry.  Do not modify or commit the untracked
6430-line `chapter6_entropy.py`, `unified_free_energy.py`, or their tests.

## Verification gates

1. `l_p -> infinity` reproduces rigid common-field partitions and segment
   order for fixed finite lengths.
2. `rho_s -> 0,D_s -> 0` reduces to the Chapter 5 WLC angular theory plus the
   declared thin-tube end corrections.
3. Field equation (1) matches finite differences of equation (6).
4. Density derivatives match equations (4) and (7) after field re-minimization.
5. Pressure matches both the Legendre transform and virial decomposition.
6. The tail diagnostic uses equation (8), not terminal weight alone.
7. Coexistence closes monomer chemical potential, solvent chemical potential,
   and pressure.
8. Length, modal, persistence, and solvent-reservoir refinement are reported
   separately.

## Claim boundary

Passing these gates closes a homogeneous uniaxial, explicit-solvent,
finite-persistence second-virial theory.  It does not establish finite-packing
accuracy, biaxial/spatial order, electrostatics, or microscopic `J`, `U`, and
`l_p` values.
