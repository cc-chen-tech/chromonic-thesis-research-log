# Chapter 6 L60-L200 Low-Tensor Transport Design

## Objective

Close, or fail closed with an explicit budget, the angular Galerkin bridge
left open by the finite `P2468` slice-response theorem.  The precise object is
the fixed-mass low response of the same axisymmetric `P60` source potential
when its transfer generator is represented beyond degree 60.

The authoritative `L60` and `L200` solves have identical density, multiplier,
and field coefficients, with zero field coefficients above `P60`.  Therefore
this package treats angular propagation error, not transport to a new
self-consistent source.

## Alternatives

### A. Direct L200 tensor recomputation

Recompute the exact center `C2` and `C3` tensors at `L200` and compare them
with `L60`.  This is a useful independent diagnostic but does not control the
whole `P2468` ball or the omitted degrees above 200.

### B. Generic resolvent-norm transport

Apply the existing full-resolvent and high-row bounds without preserving
harmonic bandwidth.  This is rigorous but discards the large diffusion gap in
the exterior block and is expected to spend more than the available response
margin.

### C. Marked block Schur/Feshbach transport

Split the even Legendre space into

```text
E0 = span(P0,...,P60)
E1 = span(P62,...,P120)
E2 = span(P122,...).
```

Retain the finite `E0-E1` source coupling, bound `E1-E2` by finite support and
diffusion, and mark every semigroup path that starts and ends in `E0` but
visits `E1` or `E2`.  This is the selected approach because it isolates
exactly the contribution missing from the `L60` tensor while preserving the
large exterior spectral gap.

## Block Majorant

At each certified `P2468` base cell, build an outward symmetric comparison
generator from:

- the cell's fixed-mass spectral gap;
- the exact finite `P60` source field embedded through a finite audit degree;
- the cell's generator and multiplier displacement bounds;
- finite Arb Frobenius bounds for every retained cross block;
- the diffusion upper bound beginning at `P122`.

For a unit interaction-energy direction

```text
x = (x2,x4,x6,x8),  ||x||2 <= 1,
```

bound each direction block by

```text
D_ij = sqrt(sum_k ||sqrt(w_k) G_k[i,j]||_F^2).
```

This Cauchy-Frobenius envelope is uniform over the complete `P2468` unit
sphere.  Add the depth-5 artifact's outward multiplier derivative bounds to
the diagonal coefficient blocks.

## Fixed-Mass Reconstruction

Use a marked-departure aggregate/mass jet through order four.  Its marked
entry contains every all-length path that leaves `E0` at least once.  Convert
the coefficient bounds to normalized `C2`, `C3`, and `C4` angular-projection
charges.  Apply the existing base-multiplier shift bracket and fixed-mass
Legendre-Schur majorant before composing with the finite `L60` bounds.

The transported low-response theorem uses:

```text
a0_transport = a0_L60 + delta_C2,
C3_transport = C3_L60 + delta_C3,
C4_transport = C4_L60 + delta_C4,
a_R = a0_transport + C3_transport R + C4_transport R^2/2.
```

Every scalar composition is rounded outward.  A direct exact `L200` center
calculation must lie below the transported center bound, but is not itself a
proof gate.

## Artifact Audit

The depth-5 `P2468` artifact and every reused cover must be checked for:

- immutable SHA-256 identity;
- exact certificate ID;
- exact source/bounds key uniqueness;
- zero failed or foreign records;
- the declared retained-leaf count;
- replay from the compressed artifact without writing a new checkpoint.

Smoke rows never satisfy an authoritative gate.

## Claim Boundary

The package may set

```text
finite_angular_transport_certified=1
uniform_l200_low_block=1
```

only if the marked departure, fixed-mass reconstruction, direct-center
containment, and final conditional Schur budget all close.

The statement remains conditional on the certified `P60` source and the
axisymmetric `P2468` base ball.  It does not transport a nonzero high-mode
self-consistent source.  The following flags remain false:

```text
nonzero_p10_base
nonzero_p12_plus_base
continuum_source
continuum_coercivity
full_sphere
```

If any bound exceeds the available budget, the checker exits nonzero, reports
the first failed gate and numerical deficit, and preserves every broad claim
as false.  No new `P14`, `P16`, or higher-mode grid is started.

## Verification

1. Unit tests prove block-envelope containment against sampled directions and
   reject malformed or promoted records.
2. The depth-5 artifact passes hash, key, failure, and count audits.
3. The authoritative checker replays existing artifacts and prints every
   finite, tail, Schur, and final-budget term.
4. Focused tests, the complete Chapter 6 regression, paper contract,
   claim-ledger audit, and `git diff --check` pass on a clean frozen SHA.

