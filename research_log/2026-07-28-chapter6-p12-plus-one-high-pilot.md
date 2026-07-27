# Chapter 6 P12+ exactly-one-high pilot

## Missing C1 sector

The certified P2468 low block and the P10+ C2/C3/C4 multihigh ledger do not
by themselves control the exactly-one-high fourth-response sector. The P10
one-high direction was already enclosed leafwise, but the orthogonal sum over
P12 and every higher even insertion degree remained open.

For one P2468 leaf, split the insertion degrees into

```text
finite band = P12,P14,...,P120,
degree tail = P122,P124,...
```

For each finite-band degree, add the signed L60 projection and its matched
P122+ internal-state exterior response before taking the orthogonal degree
sum. For insertion degrees P122 and above, the direct L60 projection
vanishes. One normalized marked-path block majorant and the exact Onsager
square tail then sum the infinite remainder.

The two insertion-degree sets are orthogonal, so the complete bound is

```text
B_P12+ = sqrt(B_finite^2 + B_tail^2).
```

This is stronger than a triangle sum and follows from the Legendre
interaction-energy decomposition; no fitted decay law is used.

## Authoritative pilot

The first 128-bit Arb pilot used depth-5 leaf `4.0.0.0`, which maximizes
several earlier finite response constants. At fixed commit `700a3e2`, Python
3.12 and python-flint 0.9.0 reported

```text
finite degree count                         = 55
largest matched degree                      = P12
largest matched degree upper                =  769.231361938885
finite P12--P120 orthogonal upper           =  848.650563337126
P122+ insertion-degree tail upper           = 1415.43117628735
complete P12+ one-high upper                = 1650.34941556587
mixed fourth-response target                = 2701.73608171408
target margin factor                        =    1.63706912986527
elapsed time                                = 1102.247048 s
```

The pilot closes:

```text
p12_plus_one_high_sector_enclosed = 1.
```

## Interpretation

The infinite insertion-degree tail is larger than the finite band but remains
summable because the Onsager eigenvalue tail is inverse cubic and the
interaction-energy directions are square summable. The P12 finite direction
is the largest individual matched contribution on this leaf. The result
supports a complete 478-leaf cover without changing the physical P2468
radius or the mixed fourth-response target.

The single-leaf runtime is approximately 18.4 minutes on one local core.
Therefore the complete cover must use deterministic local/remote shards and
append one certificate record after each completed leaf. A serial local run
would be computationally inappropriate.

## Claim boundary

Established by this pilot:

- the exact finite-degree domain P12 through P120;
- matched finite/internal-exterior response on leaf `4.0.0.0`;
- analytic summation of every insertion degree P122 and above;
- a positive complete P12+ one-high margin on that leaf.

Not established:

```text
all 478 P2468 leaves enclosed = 0
nonzero high base enclosed    = 0
continuum source enclosed     = 0
continuum coercivity          = 0
full-sphere closure           = 0
```

The next result is the resumable 478-leaf cover. Only that cover may promote
the full-P2468-ball P12+ one-high flag.

## Reproduction

```bash
PYTHONPATH=src:. python \
  scripts/check_chapter6_wlc_p12_plus_one_high_cell.py \
  --mode full \
  --leaf-id 4.0.0.0
```

