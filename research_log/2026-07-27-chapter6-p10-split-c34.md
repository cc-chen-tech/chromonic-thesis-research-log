# Chapter 6 P10-count split for the C3/C4 multihigh sectors

## Why the unsplit P10+ hull fails

Replacing the minimum high degree `P12` by `P10` in the existing common
direction hull is rigorous but too coarse. On two previously extremal P2468
leaves it gives

```text
leaf 2.0.3.0:
  normalized C3 upper =  7064.79300965863
  normalized C3 target = 5215.01241179874
  normalized C4 upper = 27913.8412854073
  normalized C4 target = 16361.8653807506

leaf 4.0.0.0:
  normalized C3 upper =  7327.09526434749
  normalized C3 target = 5215.01241179874
  normalized C4 upper = 29301.6335519056
  normalized C4 target = 16361.8653807506
```

This does not identify a physical high-mode instability. The entrywise hull
mixes the distinguished `P10` direction with every `P12+` direction before
the nonlinear fixed-mass response is evaluated.

## Orthogonal P10-count decomposition

Split the high interaction-energy Hilbert space as

```text
H_high = span(P10) direct-sum H_12+.
```

For a fourth-tensor sector with `k` high slots, let `r` be the number of P10
slots, `s=k-r` the number of P12+ slots, and `4-k` the number of marked low
slots. Different values of `r` have disjoint Legendre multi-indices and are
therefore orthogonal in Frobenius norm.

If `C_(k,r)` bounds the normalized fixed-slot response, the complete
ordered-slot block is bounded by

```text
B_(k,r)
  = sqrt(4! / (r! s! (4-k)!))
    * q10^(r/2) * Q12^(s/2) * C_(k,r),
```

where `q10` is the P10 generator square and `Q12` is the P12+ generator
square sum. The sector bound is

```text
B_k = sqrt(sum_(r=0)^k B_(k,r)^2).
```

This is a Pythagorean sum, not a triangle inequality.

## Polarization identities used for the P10 blocks

The Arb cell checker uses the following exact reductions.

For C4:

```text
r=1: T(P10,t1,t2,t3), three-tail polarization, divisor 3!
r=2: T(P10,P10,t1,t2), two-tail polarization, divisor 2!
r=3: T(P10,P10,P10,t), one marked tail insertion
r=4: T(P10,P10,P10,P10), direct fixed-mass fourth jet
```

For C3, with one marked low direction `u`:

```text
r=1: T(P10,u,t1,t2), two-tail polarization, divisor 2!
r=2: T(P10,u,P10,t), quadratic polarization in P10 +/- t
r=3: T(u,P10,P10,P10), one marked low insertion
```

The four low components are combined in Euclidean norm. Every common path
contains its fixed-mass multiplier coefficients and exact infinite
chain-length sum.

## First authoritative leaf

On leaf `4.0.0.0`, using the already certified complete P12+ constants,

```text
q10                                  = 0.0711119641292399
Q12                                  = 0.335242517462372

C3 P10-count constants (r=1..3)      =
  (224.690751189550, 172.860679944555, 50.0950081563505)

C4 P10-count constants (r=1..4)      =
  (25.9534892765947, 10.9547234847307,
   1.82437383998419, 90.1387692651008)

C3 orthogonal block contributions    =
  (511.133614148073, 69.5834967770584,
   24.6552301404795, 1.89993375425902)

C4 orthogonal block contributions    =
  (2602.89382833757, 2.68680239526623,
   0.639703625857311, 0.0400624393761657,
   0.455823773693177)

C3 combined Frobenius upper          =  516.440630331643
C4 combined Frobenius upper          = 2602.89533387456
mixed fourth-tensor target           = 2701.73608171408
C4 absolute margin                   =   98.8407478395166
```

Thus the exact P10-count split closes this cell even though the unsplit P10+
hull fails it.

## Authoritative 478-leaf finite cover

The same P10-count decomposition has now been transported over every leaf of
the physical `P2468` cover:

```text
source leaves                              = 478
enclosed leaves                            = 478
failed leaves                              =   0
maximum finite C3 combined upper           =  516.440630515539
maximum finite C3 leaf                     = 4.0.0.0
maximum finite C4 combined upper           = 2602.89533387464
maximum finite C4 leaf                     = 4.0.0.0
mixed fourth-tensor target                 = 2701.73608171408
finite C4 absolute margin                  =   98.8407478394413
```

The committed deterministic artifact is

```text
data/processed/chapter6-p10-split-c34/
  chapter6_p10_split_c34_cover_v1.jsonl.gz
```

Its gzip SHA256 is
`1d78b0a02331906c6239183a991535b3c2f02e1d946a72d3287d99b6b796fb43`.

## Current boundary

Established:

- the exact orthogonal P10-count budget formula;
- finite-angular P10-containing C3/C4 blocks on all 478 P2468 leaves;
- complete P12+ fixed-mass C3/C4 contribution in the same budget.

Still open:

```text
P122+ exterior paths mixed with P10 = 0
nonzero P10 base coordinate         = 0
continuum source enclosed           = 0
continuum coercivity                = 0
full-sphere arbitrary orientation   = 0
```

The finite P10-count cover is therefore closed. It is not yet the complete
P10-containing all-degree result because mixed `P122+` paths must be
transported with the same P10-count resolution.
