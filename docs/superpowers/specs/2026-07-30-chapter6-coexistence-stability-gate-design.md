# Chapter 6 Coexistence Stability Gate Design

> **Audit correction (2026-07-31).** The old P2468/P10/P12 package is
> mixed-source (L60 low-cover cells and unrecorded L120 P10/P12 responses).
> This design remains the intended Chapter 5 interface, but its C1 input is
> currently open and must be rebuilt on one frozen source operator.

## Goal

Connect the completed P10/P12 C1 certificate to the Chapter 5 annealed-WLC
coexistence solution without changing either calculation.

The key distinction is:

```text
chemical-potential and pressure equality select a candidate tie line;
stability certificates decide whether the ordered endpoint is admissible.
```

The P10/P12 certificate is therefore not an additive pressure or chemical
potential term. It is a post-solution necessary gate on the nematic phase.

## Why a New Thermodynamic Correction Is Wrong

The Chapter 5 WLC Helmholtz ledger already contains:

```text
F_5 = F_ideal+stacking + F_single-chain + F_excluded + F_meanfield.
```

The tracked Chapter 6 spherical-WLC coexistence code derives the same
stationary branch, monomer multiplier, and pressure in the larger angular
representation. Adding a second Chapter 6 copy of mixing, stacking,
orientational, or excluded-volume chemical potentials to the Chapter 5
residual would double count the existing physics.

The completed P10/P12 work changes the evidentiary status of the nematic
endpoint, not the Helmholtz functional.

## Candidate Coexistence Conditions

For the annealed aggregate population, reaction equilibrium reduces
cross-phase chemical equilibrium to equality of the physical monomer
multiplier. A candidate tie line must satisfy

```text
R_mu = lambda_I - lambda_N = 0,
R_Pi = Pi_I - Pi_N = 0,                                      (1)
```

with both aggregate-length tails normalizable. These conditions are already
implemented by the authoritative Chapter 5 infinite-length coexistence
solver.

Equation (1) is necessary but not sufficient: a stationary nematic root may
still be a saddle in an omitted angular direction.

## Source Identity

The P2468/P10/P12 certificate was built around the nematic endpoint of the
same authoritative coexistence problem:

```text
beta = 1,
J = 0.3,
excluded-volume scale = 0.7,
l_p = 10,
U = 0.4.
```

The coexistence source is solved at axisymmetric degree 12. The certificate
source continues the same nematic density and physical parameters to degree
60 before constructing the P2468 energy ball. The combined checker must
verify:

1. the Chapter 5 coexistence residual and both tail gates;
2. equality of the coexistence nematic density and certificate-source
   density;
3. convergence of the continued certificate source;
4. equality of the physical model signature read from the actual phase state;
5. integrity of the 478-leaf P2468 source artifact;
6. exact-key P10/P12 C1 replay;
7. frozen raw and compressed P10/P12 artifact hashes.

Without this identity check, a valid stability artifact could be attached to
the wrong phase point.

## C1 Admissibility Gate

On every one of the 478 certified P2468 leaves, the completed artifact bounds
the exactly-one-high fourth response at zero high-mode base:

```text
B_C1 = sqrt(B_P10^2 + B_P12+^2) < B_target.                    (2)
```

The gate also requires a positive projected spectral gap. Combining equations
(1) and (2) establishes:

> The authoritative finite-cutoff annealed-WLC tie line satisfies monomer
> chemical-potential equality, pressure equality, and normalizable aggregate
> tails; its nematic endpoint additionally passes the complete exactly-one-
> high P10/P12+ C1 admissibility test on the certified axisymmetric P2468
> low-mode ball at zero P10/P12+ base.

This rules out one specific omitted-high-mode mechanism for false stability.
It does not prove that every angular perturbation has positive curvature.

## Fail-Closed Theorem Ledger

The combined row closes only if all of these are true:

```text
coexistence candidate closed
source identity closed
P2468 artifact integrity closed
478/478 exact C1 leaves enclosed
positive C1 target margin
positive projected spectral gap.
```

The row must keep these broader flags false:

```text
nonzero_p10_base
nonzero_p12_plus_base
continuum_source
continuum_coercivity
full_sphere
global_phase_selection
modal_converged_binodal.
```

## Relation to the Continuous Problem

The gate identifies exactly where the finite certificate enters a future
continuous theorem. Let `H_N` be the projected Hessian of the nematic
endpoint. The P10/P12 C1 result controls variation of selected high-mode
blocks while the low source moves inside the certified P2468 ball. A
continuous local-minimum theorem still needs:

1. nonzero-high-base transport or a proof that the relevant branch remains at
   zero high base;
2. a continuum source enclosure;
3. a uniform coercive lower bound after removing Goldstone rotations.

Thus the current gate is a necessary phase-admissibility condition and a
well-defined input to a later coercivity proof, not that proof itself.

## Verification

1. A closed synthetic coexistence+C1 row closes the finite gate.
2. Chemical-potential, pressure, tail, source-density, artifact-integrity, or
   C1 failures each fail closed.
3. The exact C1 norm and target margin identities are checked.
4. Every broad claim remains false.
5. Smoke mode tests framework logic only.
6. Full mode solves the authoritative coexistence/source identity and replays
   immutable artifacts.
