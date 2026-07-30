# Chapter 6 P10 support-hull pilot

## Structural sharpening

The earlier P10 exactly-one-high certificate enclosed the twenty normalized
cubic common paths through only two entrywise Arb hulls: P8-free and
P8-active. That grouping discarded the support pattern of each cubic
direction and produced a complete P10 upper bound of
`2159.000366224783` on depth-5 leaf `4.0.0.0`.

The present refinement partitions the same twenty paths by the deterministic
pair

```text
(P8 activity, number of nonzero P2468 coordinates).
```

The six group sizes are

```text
(3, 6, 1, 1, 6, 3).
```

They are nonempty, disjoint, and exhaustive. No P2468 radius, physical
parameter, angular degree, projection boundary, or mixed fourth-response
target is changed. The partition is fixed by the cubic frame rather than
fitted to numerical response data.

## Sharp decision threshold

On this leaf, the independently certified P12+ exactly-one-high companion is

```text
B_P12+ = 1650.34941556587.
```

Legendre insertion degrees P10 and P12+ are orthogonal. Therefore the P10
upper required to close their combined C1 diagnostic is computed with
downward-rounded arithmetic as

```text
B_P10 < sqrt(target^2 - B_P12+^2)
      = 2139.09435551056.
```

The checker recomputes this threshold and the outward-rounded orthogonal
combination from their primitive fields before accepting a row.

## Authoritative pilot

The 128-bit Arb pilot ran on fixed commit
`5fc3fd4e7dd5a8f048ba184981a47dcb13eefade`, using Python 3.12.13 and
python-flint 0.9.0. It reported

```text
leaf                                             = 4.0.0.0
support groups                                   = 6
support group sizes                              = 3,6,1,1,6,3
finite P10 Frobenius upper                       = 1235.07611319858
matched P122+ exterior P10 upper                 =   42.4431160987942
complete P10 upper                               = 1277.51922929737
sharp P10 acceptance ceiling                     = 2139.09435551056
complete orthogonal P10 + P12+ diagnostic upper  = 2087.03343880331
mixed fourth-response target                     = 2701.73608171408
elapsed time                                     =  700.697077 s
```

Hence

```text
p10_support_hull_leaf_enclosed = 1
```

and the P10-only sharp-ceiling margin factor is approximately `1.6744`.
The combined P10+P12+ diagnostic margin factor is approximately `1.2945`.

## Interpretation

The old two-hull estimate missed the combined C1 target by less than one
percent, but the six structural hulls reduce the complete P10 upper by about
forty percent. The dominant loss was therefore not physical growth in the
P10 response. It was interval dependency introduced by mixing cubic paths
with different support patterns inside the same hull.

This is a reproducible numerical-certificate improvement, not a new
continuum theorem. Its value is that it makes a complete P10+ C1 leafwise
certificate computationally plausible without shrinking the physical
neighborhood.

## Claim boundary

Established by this pilot:

- exact partition of the twenty cubic paths into six structural classes;
- finite L120 P10 support-hull enclosure on leaf `4.0.0.0`;
- unchanged matched P122+ internal-state exterior enclosure on that leaf;
- complete P10 bound below the P12-conditioned sharp ceiling;
- complete orthogonal P10+P12+ diagnostic below the mixed target on that
  leaf.

Not established:

```text
all 478 P2468 leaves enclosed = 0
complete P10+ C1 sector       = 0
nonzero P10 base enclosed     = 0
continuum source enclosed     = 0
continuum coercivity          = 0
full-sphere closure           = 0
```

The next authoritative result is a resumable 478-leaf support-hull cover.
Only after that cover and the independent P12+ 478-leaf cover both replay
successfully may a combined full-P2468-ball P10+ C1 flag be considered.

## Reproduction

```bash
PYTHONPATH=src:. /tmp/chapter6-pr15-verify.acfcyR/bin/python \
  scripts/check_chapter6_wlc_p10_support_hull_cell.py \
  --mode full \
  --leaf-id 4.0.0.0
```
