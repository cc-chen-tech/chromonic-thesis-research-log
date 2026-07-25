# Chapter 6 WLC: signed L120 source-adjacent cell

## Purpose

The corrected angular-projection ledger requires the finite signed response
and the marked exterior response to meet at the same cutoff.  The previous
finite cell ended at P60 while the useful exterior comparison began at P122,
leaving every path that entered P62--P120 without visiting P122 uncovered.

This calculation moves the signed source-adjacent P2468 cell to L120.  It
retains only the 20 cubic directions required for a one-high tensor, rather
than reconstructing the unrelated 35-component pure fourth tensor.

## Equivalence check at L60

The lightweight cell was first replayed for P14 at L60.  It reproduced the
previous full-cell result exactly:

```text
correlated P14 Frobenius upper = 1.23390303268436
maximum directional upper     = 0.107855434413068
mixed fourth target           = 2701.73608171408
target margin factor          = 2189.58541323661
elapsed time                  = 194.26 s
```

The earlier 35-direction run took `335.40 s`.  The equality verifies that the
15 omitted directions were used only for the full fourth-tensor
reconstruction and not by the correlated one-high tensor.

## Authoritative L120 result

The source root was continued through L60, L80, L100, and L120.  At L120 the
new source coefficients above P60 remain zero, while the response propagator
acts on the full 61-dimensional even-Legendre space.

The 128-bit Arb run reports:

```text
maximum degree                         = 120
matrix dimension                       = 61
root maximum absolute residual         = 3.03101510588211e-12
source-adjacent spectral gap lower     = 0.199941991577121
P10 correlated Frobenius upper         = 8.65079417444810
P12 correlated Frobenius upper         = 3.11122459381638
P14 correlated Frobenius upper         = 1.22487414144928
P10 target margin factor               = 312.310757513364
P12 target margin factor               = 868.383493459083
P14 target margin factor               = 2205.72546214207
signed L120 projection enclosed        = 1
elapsed time                           = 1110.76 s
```

For comparison, the L60 bounds were

```text
P10 = 8.71032855313857
P12 = 3.13318174834171
P14 = 1.23390303268436.
```

The L120 values are slightly smaller.  No monotonicity theorem is inferred
from one refinement step, but the result excludes growth of these three
signed sectors under the L60-to-L120 projection refinement.

## Claim boundary

Established:

- one interval-Newton P2468 source-adjacent cell on L120;
- all 20 cubic common-direction fixed-mass jets;
- signed P10, P12, and P14 one-high tensors in the same L120 projection;
- finite aggregate-length tails used by those jets;
- a direct L60 equivalence replay of the lightweight evaluator.

Not established by this run:

```text
P122+ projection exterior enclosed       = 0
matched L120 plus P122+ certified         = 0
P16-and-higher degree tail summed         = 0
full P2468 ball enclosed                  = 0
continuum source enclosed                 = 0
continuum coercivity                      = 0
```

The next checker must use the L120 cell's own generator and multiplier
displacement bounds in the P122+ comparison.  Reusing the L60 displacement
constants would reintroduce a hidden mismatch even though the displayed
angular cutoffs agree.
