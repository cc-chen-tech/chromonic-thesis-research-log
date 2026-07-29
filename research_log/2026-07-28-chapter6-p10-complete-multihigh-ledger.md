# Chapter 6 complete P10+ multihigh ledger

## Missing lower-order tail

The finite `P10--P120` C2 cover and the count-resolved P10/P122+ C3/C4
cover were separately closed, but they did not imply a complete P10+
multihigh theorem. The missing term was the fixed-mass `P122+` exterior
contribution to the two-high C2 sector.

The existing bivariate marked-tail jet already contains total order two.
The v2 certificate now exports its two P10-count blocks:

```text
r=1: one P10 insertion and one P12+ insertion
r=2: two P10 insertions
```

The pure `r=0` block uses the previously certified leafwise P12+ exterior
C2 constant. The three mutually orthogonal blocks have exact ordered-slot
multiplicities

```text
(6, 12, 6).
```

## Authoritative cover

The 478-leaf v2 cover gives:

```text
enclosed leaves                         = 478
failed leaves                           = 0
maximum C2 exterior sector upper        =    0.359952324327845
maximum C2 exterior leaf                = 2.0.3.0
maximum complete C3 sector upper        =  516.508199618606
maximum complete C3 leaf                = 4.0.0.0
maximum complete C4 sector upper        = 2603.24614023623
maximum complete C4 leaf                = 2.0.3.0
mixed fourth-tensor target              = 2701.73608171408
```

The finite C2 normalized constant is converted to the same fourth-tensor
sector norm before the exterior increment is added:

```text
finite P10+ C2 sector upper             =   38.0313137171504
P122+ C2 exterior sector upper          =    0.359952324327845
complete fixed-mass P10+ C2 sector      =   38.3912660414782
C2 margin factor                        =   70.3737167405499
```

Together with the complete C3/C4 rows, this closes

```text
full_p10_plus_multihigh_sector_enclosed = 1.
```

## Independent computation

The cover was split into disjoint 320-leaf local and 158-leaf remote shards.
Both shards had zero failed records. The remote 158-leaf shard was also
recomputed locally; all discrete fields and closure flags agreed. Across
floating-point diagnostics, the maximum relative local/remote difference was
approximately `1.1e-7`.

The committed artifact is:

```text
data/processed/chapter6-p10-split-c234-mixed-tail/
  chapter6_p10_split_c234_mixed_tail_cover_v2.jsonl.gz
```

## Claim boundary

Established:

- finite `P10--P120` C2 over every certified P2468 leaf;
- count-resolved P122+ fixed-mass C2 exterior transport;
- complete P10-containing C3/C4 transport;
- one fail-closed P10+ C2/C3/C4 ledger.

Not established:

```text
nonzero P10 base coordinate       = 0
full P2468 local theorem          = 0
continuum source enclosed         = 0
continuum coercivity              = 0
full-sphere arbitrary orientation = 0
```

This is the complete axisymmetric, zero-P10-base P10+ multihigh sector. It is
not the final Chapter 6 arbitrary-orientation theorem.
