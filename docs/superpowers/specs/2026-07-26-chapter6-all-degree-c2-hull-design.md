# Chapter 6 finite all-degree C2 hull design

## Objective

Lift the finite `L=60`, axisymmetric Chapter 6 two-high result from the fixed
pair `P16/P18` to a uniform normalized constant for every even high-degree
pair.  This is a finite angular theorem and must not be labeled continuum
source closure or continuum coercivity.

## Alternatives

### Pair enumeration

Evaluate all even pairs from `P16` through `P120` on every P2468 cover cell.
This is exact but requires 1431 high-pair tensors per cell and is not a
reasonable first implementation.

### Generic operator derivative bound

Use only high-direction operator norms and a dimension-free semigroup
derivative estimate.  The existing absolute-value theorem misses the fourth
response budget by about three orders of magnitude because it discards the
fixed-mass Schur correlation and harmonic selection structure.

### Normalized entrywise hull

For high degree `l`, divide the physical high generator insertion by its
Hilbert weight:

```text
D_l / h_l = -G_l / sqrt(2l+1).
```

Build one symmetric Arb matrix whose entries contain the corresponding entry
of every even normalized direction `P16,...,P120`.  Pass two independent
occurrences of this hull to the correlated two-high Schur evaluator.  Interval
evaluation then encloses every ordered pair while preserving the total Schur
formula.

This is the selected route.

## Selection tail

The `L=60` state basis contains Legendre degrees at most 60.  The Gaunt
coefficient

```text
integral P_i P_j P_l
```

vanishes when `l > i+j`; therefore every high insertion above `P120` is
exactly zero on this finite state space.  The hull builder must require the
complete even sequence from its minimum degree through `2 L`, and must expose
a checked `gaunt_selection_tail_zero` flag.

## Components

1. `chapter6_wlc_high_direction_hull.py`
   - validates the even degree sequence and finite symmetric matrices;
   - encloses each binary64 Gaunt matrix with Arb;
   - divides by an enclosed `sqrt(2l+1)`;
   - takes an entrywise Arb union;
   - records the exact finite selection limit and claim boundaries.

2. Unit tests
   - every explicit normalized direction is contained entrywise;
   - the hull remains symmetric;
   - incomplete degree sequences and insufficient selection limits fail;
   - no continuum flag is promoted.

3. Source/cell checker
   - evaluates the normalized hull in both high slots;
   - compares the fixed-slot low-pair Frobenius upper directly with the
     normalized `C2` target;
   - records the hull degree range and selection-tail certificate.

4. Cover replay
   - only after source and difficult-cell checks pass;
   - use a new certificate ID and checkpoint;
   - require all 478 P2468 leaves, with adaptive refinement only on failures.

## Success Criteria

The finite all-degree C2 claim closes only if:

- every even normalized high direction `P16,...,P120` is contained;
- `P122+` vanishes by the finite Gaunt selection rule;
- both independent high slots use the certified hull;
- every retained P2468 cover leaf is closed;
- the uniform fixed-slot Frobenius upper is below
  `4440.119656846766`;
- checkpoint replay has no missing or failed leaves.

The result still does not establish non-axisymmetric/full-sphere closure,
the angular continuum limit `L -> infinity`, continuum source closure, or
continuum coercivity.
