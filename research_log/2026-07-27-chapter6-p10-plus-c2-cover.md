# Chapter 6 finite P10+ quadratic multihigh cover

## Result

The normalized two-high response has been transported from the earlier
`P12+` boundary down through `P10` on every retained leaf of the physical
`P2468` ball:

```text
source leaves                                = 478
enclosed leaves                              = 478
failed leaves                                = 0
high degrees                                 = P10, P12, ..., P120
high generator square sum Q10+               = 0.406354481591612
maximum normalized C2 upper                  = 38.2085580754722
normalized C2 target                         = 2714.32748157262
target margin factor                         = 71.0397779526539
worst C2 leaf                                = 4.0.0.0
minimum projected spectral gap               = 0.176772957039595
```

Therefore

```text
full P2468 ball finite P10+ C2 enclosed      = 1
P10+ fixed-mass angular tail enclosed        = 0
continuum source enclosed                    = 0
continuum coercivity                         = 0
```

## Reduction

For two high directions `h_l,h_m`, the correlated fixed-mass identity
reconstructs

```text
T(h_l,h_m,.,.)
```

as a quadratic tensor over the four `P2468` low coordinates. The exact
quadratic frame supplies the low-pair Frobenius multiplicities. An Arb hull
contains every normalized finite high insertion from `P10` through `P120`;
Gaunt selection makes the direct projected contribution of every degree
above `P120` exactly zero.

Let

```text
Q10+ = sum_(even l>=10) q_l.
```

The orthogonal high-degree product sum gives the C2 sector factor

```text
sqrt(binomial(4,2)) Q10+.
```

With mixed fourth-tensor allowance `M=2701.73608171408`, the normalized
fixed-slot response must obey

```text
C2 < M / (sqrt(6) Q10+) = 2714.32748157262.
```

The certified maximum `38.2085580754722` is smaller by a factor of about
`71.04`.

## Artifact integrity

The raw checkpoint and certified depth-5 source artifact have identical
478-element bounds-key sets. A zero-recomputation replay from the
deterministically compressed artifact returns

```text
retained_leaf_count = 478
failed_leaf_count   = 0
check               = passed
```

The artifact hashes are

```text
raw sha256 =
  e4a9cd2e89adc089375706b7b29255ba608c9674e2fa7849fbacb6887ebdbb9b
gzip sha256 =
  17dfd9ae66df0bad970a9555cf4600f23651b81c1dd96fa5beeff474d07a0c74
```

## Claim boundary

Established:

- the finite `P10--P120` two-high quadratic block;
- the complete 478-leaf `P2468` base cover;
- the exact high-degree product normalization and Gaunt-selection cutoff.

Not established:

- fixed-mass exterior paths involving `P122+`;
- the P10-containing C3/C4 blocks over all leaves;
- a base field with nonzero P10 coordinate;
- the continuum source or continuum coercivity;
- full-sphere arbitrary orientation.

The next finite step is the P10-count C3/C4 cover. Its single-leaf pilot
closes after splitting the tensor by the exact number of P10 slots; the
478-leaf transport is running separately.

## Reproduction

```bash
PYTHONPATH=src:. .venv/bin/python \
  scripts/check_chapter6_wlc_p10_plus_c2_cover.py \
  --mode full \
  --workers 1 \
  --checkpoint \
  data/processed/chapter6-p10-plus-c2/chapter6_p10_plus_c2_cover_v1.jsonl.gz
```
