## What changed

- adds fail-closed q=0 Fredholm/coercivity and finite-wavevector
  identifiability certificates;
- adds the preconditioned stationary-source radii reduction, L400 high-sector
  rescaling, selected Arb low-direction bounds, and the conditional
  WLC-smoothed O(L^-5) high-sector theorem;
- adds exact correlated all-length one-high identities and source-specific Arb
  enclosures, including the P14/P16 distinct-high cross sector;
- pins the rigorous NumPy 2.0.2/python-flint environment and removes known
  false Accelerate warnings from audited paths;
- freezes the homogeneous, apolar, axisymmetric, annealed-length WLC-Onsager
  I/N model boundary at beta=1, J=0, d=1, U=0;
- assembles the complete parent-controlled coexistence residual and proves its
  phase-fraction block is an exact scalar Schur reduction;
- evaluates the preselected parent density rho_0=2.0 on the same nine-point
  l_p=10,...,300 continuation;
- adds a full Arb enclosure of the finite-modal coexistence residual,
  Jacobian, log-persistence derivative, and all-length resolvent derivatives;
- proves a unique baseline P20 root by strict Krawczyk inclusion and a nonzero
  uniform tangent tube in persistence length;
- selectively integrates the later Chapter 6 finite-source all-degree
  C2/C3/C4 and projected P122+ tail certificates;
- hardens all finite-cover artifact and checkpoint provenance so stale,
  substituted, missing, duplicated, or configuration-mismatched evidence
  fails closed.

## Fixed-parent branch result

For every final angular cutoff on the tracked branch, rho_0=2.0 lies strictly
inside the I/N tie line. The exact lever rule produces phase fractions in
(0,1). All nine rows have positive isotropic and nematic tail gaps, physical
isotropic-to-nematic pressure crossings, modal error below 5e-4, zero displayed
lever residual, and maximum unified residual 1.3303e-5 below the production
2e-5 tolerance.

This is a parent-controlled section of the existing binodal endpoints. It is
not a parent-dependent endpoint fit.

## Rigorous local binodal result

At l_p=10 in the retained P20 basis, the complete 13-dimensional coexistence
residual is enclosed with exact analytic Gaunt/Onsager coefficients, Arb
block-exponential derivatives, and the exact-in-aggregate-length resolvent. On
the componentwise radius-1e-6 box:

- isotropic tail-gap lower bound: 0.697933037208;
- nematic tail-gap lower bound: 0.369753557757;
- Krawczyk relative image radius: 0.120390274633;
- strict inclusion: true.

Therefore the finite-modal residual has exactly one root in that box. In
affine tangent coordinates, a uniform parametric Krawczyk argument also closes
for |log(l_p/10)| <= 1e-5, with relative image radius 0.681643448048. A width
of 3e-5 fails closed.

## Source-specific angular results

At the cached baseline L400 source, the fixed-mass, energy-whitened correlated
response is enclosed as

```text
D_(P10) D_(P2)^3 F in [-0.00620853295555, -0.00614534556365].
```

The P14/P16 distinct-high source pair also closes:

```text
distinct-high Frobenius upper = 0.00105655403034674
target                        = 46.5
```

These are rigorous source-specific tensor certificates. They do not by
themselves bound the full source ball or the continuum angular tail.

## Chapter 6 finite-source cover results

At the separate Chapter 6 source and finite L60/P120 representation, the
complete 478-leaf P2468 cover replays with zero failed leaves:

```text
C2 maximum normalized upper = 3.70747584505843
C2 target                   = 4440.11965684677

C3 maximum normalized upper = 160.000417982774
C3 target                   = 10910.7345998844

C4 maximum normalized upper = 206.730017626985
C4 target                   = 43782.2095960076
```

The projected P122+ C4 return-path tail also closes:

```text
P122 tail normalized upper = 3082.84275716128
target                     = 43782.2095960076
margin factor              = 14.2018951483347
```

Artifact verification binds compressed and uncompressed SHA-256 values and
the exact 478-leaf retained set. Checkpoint schema v2 binds the artifact,
source, exact Arb high-direction hull, precision, targets, backend, and
refinement configuration; every replayed record must also match its current
leaf ID, bounds, depth, and configuration.

These Chapter 6 finite-source results are not entered into the Chapter 5 claim
ledger.

## Scientific boundary

This remains a draft progress PR. The finite-modal local binodal theorem is
exact in aggregate length, but it is not a continuum-angular theorem. The
uniform continuum stationary-source enclosure, rigorous angular
root-displacement bound, overlapping l_p=10,...,300 interval atlas, and
bounded-domain global convex-hull certificate remain open.

The Chapter 6 results close only the declared finite P2468 source ball and the
projected P122+ return path. They do not establish:

```text
full P16+ multihigh sector          = 0
full fixed-mass multiplier match   = 0
continuum source enclosed          = 0
continuum coercivity               = 0
```

The homogeneous model also does not identify q>0 smectic/columnar stability
without an additional spatial kernel.

## Validation

- complete repository suite under `PYTHONWARNINGS=error`: 2199 passed,
  1 skipped in 1474.81 s;
- complete Chapter 5 suite under `PYTHONWARNINGS=error`: 1001 passed in
  615.60 s;
- all files affected by the selected integration and hardening: 115 passed;
- deterministic Chapter 5 minimal-paper build: passed;
- C2 full replay: 478/478 retained, 0 failed, margin factor 1197.61;
- C3/C4 full replay: 478/478 retained, 0 failed;
- P122+ full checker with the complete Arb exterior expression: passed;
- artifact substitution, missing-leaf, duplicate-leaf, stale fingerprint,
  task mismatch, hidden-Arb-low-bit collision, and claim-promotion regressions
  all pass;
- independent review after both hardening rounds: Ready, with no remaining
  Critical, Important, or Minor findings;
- pushed through commit `b2f30c1`.

The PR stays draft while the continuum-angular and interval-atlas gates are
being completed.
