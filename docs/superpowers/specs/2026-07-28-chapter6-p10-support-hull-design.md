# Chapter 6 P10 Support-Hull Design

## Goal

Sharpen the existing axisymmetric P10 exactly-one-high certificate without
changing the physical `P2468` ball, the mixed fourth-response target, or the
matched `P122+` exterior construction.

At leaf `4.0.0.0`, the existing P10 and P12+ one-high bounds give

```text
sqrt(2159.00036622478^2 + 1650.34941556587^2)
  = 2717.52383150863
```

against target `2701.73608171408`. With the P12+ pilot value fixed, the P10
bound must be below

```text
sqrt(2701.73608171408^2 - 1650.34941556587^2)
  = 2139.09435551056.
```

Thus the missing improvement is `19.9061`, less than one percent of the
current P10 bound.

## Structural Partition

The exact anchored cubic frame has twenty directions in the four coordinates
`P2,P4,P6,P8`. The existing checker uses two hulls:

```text
P8-free directions
P8-active directions
```

Replace this only in the new sharp checker by six deterministic groups. A
direction belongs to the group indexed by

```text
(P8 active or free, number of nonzero coordinates).
```

The frame contains a nonempty group for every pair

```text
(free,1), (free,2), (free,3),
(active,1), (active,2), (active,3).
```

Every original coefficient-block family remains enclosed entry by entry in
exactly one Arb hull. The six groups are disjoint and exhaust all twenty frame
directions. No clustering tolerance or data-dependent partition is used.

## Evaluation

Add a general grouped-hull evaluator in
`scripts/check_chapter6_wlc_p10_correlated_box.py`. Preserve the existing
two-group evaluator and its defaults. The new support-hull entry point:

1. evaluates the same correlated P2468 cell;
2. forms the six structural coefficient-block hulls;
3. evaluates one Arb one-high jet per hull;
4. assigns each hull upper to its exact member directions;
5. reconstructs the same symmetric cubic Frobenius bound.

Add a focused support-hull cell checker. Its first authoritative run is leaf
`4.0.0.0`. It combines the sharpened finite P10 value with the unchanged
matched P122+ exterior value on the same leaf.

Only if that pilot is below `2139.09435551056` should a resumable 478-leaf
support-hull cover be added.

## Claim Boundary

The pilot and any later cover must keep these claims false:

```text
nonzero P10 base coordinate = 0
complete P10+ C1 sector     = 0 until the P12+ cover is complete
continuum source            = 0
continuum coercivity        = 0
full sphere                 = 0
```

The smoke path is framework evidence only. The full path requires 128-bit Arb
and the verified depth-5 P2468 source artifact.

## Verification

Before the full pilot:

1. test that the six support groups are nonempty, disjoint, and exhaustive;
2. test every member has the declared P8 activity and support count;
3. test the grouped evaluator forwards the six groups without changing the
   legacy two-hull default;
4. test the new checker rejects every broader claim promotion;
5. run the existing correlated-box and P10 leafwise regressions.
