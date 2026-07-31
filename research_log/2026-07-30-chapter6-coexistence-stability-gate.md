# Chapter 6 coexistence stability gate

> **Provenance correction (2026-07-31).** The P10/P12 artifacts are not bound
> to the L60 P2468 source operator: their workers use an unrecorded L120
> continuation state. Artifact replay remains valid as a diagnostic, but the
> finite coexistence-stability gate is open and cannot admit the Chapter 5
> nematic endpoint yet.

## Question

How does the completed P10/P12 C1 certificate enter the Chapter 5
coexistence problem?

It does not add another chemical-potential or pressure term. The Chapter 5
WLC Helmholtz ledger already contains the mixing, stacking, single-chain,
excluded-volume, and mean-field terms. Adding a second Chapter 6 copy would
double count the same physics.

The certificate instead enters after the thermodynamic root is found:

```text
candidate tie line:
  monomer chemical potentials equal
  pressures equal
  both aggregate tails normalizable

ordered-phase admissibility:
  the nematic endpoint matches the certificate source
  the finite P2468/P10/P12 C1 gate closes.
```

Thus coexistence and stability are conjunctive conditions, not additive
free-energy corrections.

## Authoritative source identity

The degree-12 Chapter 5 infinite-length coexistence solver was rerun with

```text
beta = 1
J = 0.3
excluded-volume scale = 0.7
l_p = 10
U = 0.4.
```

The nematic endpoint was independently continued at fixed molecular density
to the degree-60 source used by the P2468 certificate. The result was

```text
isotropic density                    = 1.62546314193793
nematic coexistence density          = 2.74598432546829
degree-60 certificate-source density = 2.74598432546829
source-density error                 = 0
degree-60 source residual            = 4.01396835599156e-13
monomer-multiplier residual          = 2.22266649529956e-13
pressure residual                    = 1.66854974281705e-10.
```

The certificate is therefore attached to the actual nematic tie-line
endpoint, not merely to a state with similar parameters.

## Immutable evidence replay

The combined checker replayed the hash-verified P2468 depth-5 artifact and the
exact-key P10/P12 artifacts without recomputing cells:

```text
P2468 artifact replay                = 1
P10/P12 exact-key replay             = 1
P10 raw and gzip hashes              = verified
P12 raw and gzip hashes              = verified
source leaves                        = 478
enclosed leaves                      = 478
failed leaves                        = 0
maximum complete C1 upper            = 2098.76995175086
mixed fourth-response target         = 2701.73608171408
minimum target margin factor         = 1.28729500794511
minimum projected spectral gap       = 0.176772956602084.
```

The authoritative command was

```bash
PYTHONPATH=src:. .venv/bin/python \
  scripts/check_chapter6_coexistence_stability_gate.py --mode full
```

and exited with status zero.

The unrelated Chapter 5 paper artifact check reports the existing mismatches

```text
data/fractionation.csv
data/rigid-scaling.csv
figures/figure2-fractionation.svg
figures/figure3-rigid-scaling.svg.
```

The identical four-file result was reproduced on the clean frozen parent
`f6c204f`. This branch does not modify or regenerate those artifacts.

## Finite theorem

The closed statement is:

> The authoritative finite-cutoff annealed-WLC tie line satisfies monomer
> chemical-potential equality, pressure equality, and normalizable
> aggregate-length tails. Its nematic endpoint is exactly the source of the
> certified P2468 low-mode ball and passes the complete exactly-one-high
> P10/P12+ C1 admissibility gate on every one of the 478 leaves at zero
> P10/P12+ base.

This is the precise way the Chapter 6 stability certificate enters the
Chapter 5 coexistence result. It rules out the certified exactly-one-high
response channel as a source of false stability for this candidate endpoint.

## Claim boundary

The result remains finite and conditional in the following exact sense:

```text
axisymmetric certified source                 = 1
P2468 low-mode ball                           = 1
zero-high-base exactly-one-high P10/P12 C1    = 1
nonzero P10 base                              = 0
nonzero P12-or-higher base                    = 0
continuum source                              = 0
continuum coercivity                          = 0
full-sphere stability                         = 0
global phase selection                        = 0
modal-converged binodal                       = 0.
```

The theorem does not say that the full Hessian is coercive. It says that a
thermodynamically valid tie-line endpoint has passed one complete and
source-identified omitted-high-mode admissibility gate.

The next mathematical bridge is no longer another angular degree. It is
either:

1. transport away from the zero high-mode base and then close continuum
   source/coercivity; or
2. prove that the physical stationary branch remains on the zero-high-base
   submanifold in the perturbation class relevant to phase selection.

Until one of those statements is closed, `full_sphere` and
`continuum_coercivity` must remain false.
