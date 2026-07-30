# Chapter 6 WLC: transporting all-degree C3/C4 to a P2468 cell

## Purpose

The finite all-degree C3/C4 source certificate leaves one immediate question:
does the bound survive when the low P2468 base state varies over a genuine
interval cell?

This calculation reuses a cell from the certified 478-leaf P2468 cover and
continues the fixed-mass high-direction jet from the cell's already enclosed
base generator.

## Base-cell continuation

Each correlated P2468 cell already exposes the common zeroth generator block

```text
G(x) - lambda(x) I
```

as an Arb matrix interval.  The new continuation evaluator:

1. recomputes the exact finite-modal infinite-length mass and susceptibility
   on that base interval;
2. verifies that the target mass remains enclosed;
3. solves the fixed-mass multiplier coefficients through fourth order for an
   interval high direction;
4. verifies every substituted mass residual;
5. returns the common generator path used by the marked-low identity.

This retains the correlation between the low base state and the molecular-mass
constraint instead of transporting independent absolute factors.

## Shared C3/C4 path

Let `H` be the normalized all-degree high-direction hull.  Since

```text
sym(H)
```

contains zero,

```text
3 sym(H) subset 4 sym(H).
```

The single fixed-mass path over `4 sym(H)` therefore encloses both:

- every signed triple required by C3 polarization;
- every signed quadruple required by C4 polarization.

Four marked-low evaluations reconstruct the P2468 low-slot Frobenius norm for
C3.  The same path's diagonal fourth derivative gives C4.  This reduces each
cell from two high-order paths to one.

## Authoritative cell

The checked bounds are

```text
P2 coordinate = [-0.0123199637623210, -0.0107799682920308]
P4 coordinate = [-0.00307999094058024, 0]
P6 coordinate = [0, 0.00615998188116048]
P8 coordinate = [0, 0.0123199637623210]
```

The 128-bit Arb result is

```text
C3 low components =
  (82.0358992256087,
   20.1114857463435,
    7.29917716251063,
    2.67957173885780)

normalized C3 upper  = 84.8222772190950
normalized C3 target = 10910.7345998844
C3 margin factor     = 128.630531478212

normalized C4 upper  = 100.231662094674
normalized C4 target = 43782.2095960076
C4 margin factor     = 436.810172365028
```

The cell, shared fixed-mass path, four marked-low responses, exact
finite-modal infinite-length sums, and both normalized comparisons close.

## Coarse-cell no-go

The whole sign orthant

```text
[-r,0] x [-r,0] x [-r,0] x [0,r]
```

does not pass the existing multiplier interval-Newton domain:

```text
lambda domain radius approximately 0.0151
Newton image radius approximately 0.0382.
```

Thus a 16-orthant global cover is too coarse.  The existing 478 validated
P2468 leaves remain the correct fail-closed starting partition.

## Full-cover execution

The resumable checker

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_all_degree_c34_cover.py \
  --mode full \
  --workers 4 \
  --checkpoint tmp/chapter6_all_degree_c34_cover_v1.jsonl
```

initializes the source and high hull once per worker, then writes one JSONL
certificate per unique `bounds_key`.

## Claim boundary

Established:

- one genuine P2468 leaf with all finite high degrees P16 through P120;
- fixed-mass C3/C4 transport from an interval base generator;
- one shared path enclosing all signed triples and quadruples;
- exact finite-modal infinite-aggregate-length sums;
- normalized C3 and C4 below target on the checked leaf.

Not yet established in this log:

```text
all 478 P2468 leaves enclosed          = 0
full P2468 ball all-degree C3/C4       = 0
full P16+ multihigh sector             = 0
angular cutoff L -> infinity           = 0
non-axisymmetric full-sphere source    = 0
continuum coercivity                    = 0
```

The 478-leaf replay must complete before either global P2468 claim can be
promoted.
