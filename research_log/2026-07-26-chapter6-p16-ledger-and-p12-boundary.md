# Chapter 6 P16+ and P12+ multihigh closure

## P16+ result

The missing quadratic cover has been completed over every retained cell of
the physical `P2468` ball:

```text
source leaves                                = 478
retained leaves                              = 478
failed leaves                                = 0
maximum finite normalized C2 upper           = 3.70747571739476
normalized C2 target                         = 4440.11965684677
finite C2 margin factor                      = 1197.61260633875
```

Combining this finite result with the previously certified `P122+` angular
tail and fixed-mass Schur correction gives

```text
finite P16+ C2 upper                         =     3.70747571739476
fixed-mass P122+ C2 tail upper               =     0.437978662446351
complete fixed-mass P16+ C2 upper            =     4.14545437984111
complete fixed-mass P16+ C3 upper            =   223.075121655141
complete fixed-mass P16+ C4 upper            = 23235.6856483367
normalized C4 target                         = 43782.2095960076
```

Therefore

```text
full P16+ multihigh sector enclosed          = 1
continuum source enclosed                    = 0
continuum coercivity                         = 0
```

This is the first complete fixed-mass `C2/C3/C4` ledger over the full
low-mode ball. It is not a continuum source theorem: the finite low source
block and its outward variation remain separate obligations.

## P12+ finite transport

The same finite C3/C4 construction was moved down from P16 to P12. The
Onsager square sum and response targets are

```text
Q12                                          = 0.335242517462372
normalized C3 target                         = 6959.43987630813
normalized C4 target                         = 24039.4615733048
```

The 478-leaf cover closes:

```text
maximum finite normalized C3 upper           = 1255.44929964820
maximum finite normalized C4 upper           = 2769.88905560649
failed leaves                                = 0
```

The worst response and all four multiplier-coefficient maxima occur on leaf
`4.0.0.0`. This reproduces the earlier single-leaf diagnostic exactly.

## Why the global P12+ tail fails

After adding the `P122+` angular exterior block, the all-chain-length
majorant, and the fixed-mass Schur correction, the global envelope gives

```text
fixed-mass P122+ C2 tail upper               =     0.439731945731296
complete fixed-mass P12+ C3 upper            =  1321.28066710326
complete fixed-mass P12+ C4 upper            = 27729.3510156260
normalized C4 target                         = 24039.4615733048
C4 margin factor                             =     0.866931994180394
```

Thus the global P12+ C4 envelope is not closed. This is not a failure of the
finite P12--P120 cover. The loss appears when one global tail calculation
combines the worst response leaf with the minimum spectral gap and maximum
generator displacement from other leaves.

## Leafwise P12+ tail closure

The controlled refinement has now been completed on all 478 leaves. For
each leaf, the tail/Schur majorant uses that leaf's correlated stability,
displacement, susceptibility, finite response, and multiplier data. Only
the final complete bounds are maximized across the union:

```text
enclosed leaves                               = 478
failed leaves                                 = 0
maximum fixed-mass P122+ C2 tail upper        =     0.438334344202105
worst fixed-mass P122+ C2 tail leaf           = 0.1.1.0/0/0/0
maximum complete fixed-mass P12+ C3 upper     =  1316.63624752229
worst complete C3 leaf                        = 4.0.0.0
maximum complete fixed-mass P12+ C4 upper     = 23159.9846443977
normalized C4 target                          = 24039.4615733048
C4 margin factor                              =     1.03797398583854
worst complete C4 leaf                        = 2.0.3.0
```

Therefore the `P122+` angular tail, exact infinite chain-length sums, and
fixed-mass correction are enclosed leaf by leaf. The earlier excess was a
dependency loss in the global componentwise envelope, not a divergent
high-angular-mode or long-chain contribution.

The three maxima occur on three different leaves. This directly demonstrates
that the failed global envelope assembled mutually incompatible extrema.

## Complete P12+ multihigh ledger

The finite P12--P120 C2 cover has also completed on the same 478 leaves:

```text
maximum finite normalized C2 upper            =    12.3621765425837
normalized C2 target                          =  3290.09322860758
finite C2 margin factor                       =   266.141906101589
worst finite C2 leaf                          = 4.0.0.0
failed leaves                                 = 0
```

Combining the finite C2 artifact with the leafwise fixed-mass tail gives the
complete angular P12+ ledger:

```text
complete fixed-mass P12+ C2 upper             =    12.8005108867858
complete fixed-mass P12+ C3 upper             =  1316.63624752229
complete fixed-mass P12+ C4 upper             = 23159.9846443977
normalized C2 target                          =  3290.09322860758
normalized C3 target                          =  6959.43987630813
normalized C4 target                          = 24039.4615733048
C2 margin factor                              =   257.028274707692
C3 margin factor                              =     5.28577265695422
C4 margin factor                              =     1.03797398583854
full P12+ multihigh sector enclosed           = 1
```

The finite C2 artifact was reproduced independently on 152 overlapping
leaves using a two-core remote run. All discrete fields and closure flags
agreed. The maximum relative difference in C2 bounds was `2.33e-8`.

This closes the axisymmetric fixed-mass angular P12+ multihigh sector over the
certified low-mode ball. It does not promote the continuum source or continuum
coercivity claims. The direct low-mode source obstruction is now the
correlated P10 response over the nonzero P2468 base field.

## Terminology

`P120/P122+` denotes the angular Legendre block boundary. It does not denote
chain length. Infinite chain length is handled independently by the scalar
length-moment majorant and is recorded by
`infinite_chain_length_sum_certified`.

## Reproduction

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_all_degree_multihigh_ledger.py \
  --mode full \
  --c2-workers 1 \
  --c2-checkpoint \
  data/processed/chapter6-all-degree-c2/chapter6_all_degree_c2_cover_v1.jsonl.gz \
  --c34-checkpoint \
  data/processed/chapter6-all-degree-c34/chapter6_all_degree_c34_cover_enriched_v3.jsonl.gz

PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_p12_plus_leafwise_tail.py \
  --mode full \
  --workers 1 \
  --source \
  data/processed/chapter6-p12-plus-c34/chapter6_p12_plus_c34_cover_v1.jsonl.gz \
  --checkpoint \
  data/processed/chapter6-p12-plus-leafwise-tail/chapter6_p12_plus_leafwise_tail_v1.jsonl.gz

PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_p12_plus_multihigh_ledger.py \
  --mode full \
  --c2-workers 1 \
  --c2-checkpoint \
  data/processed/chapter6-p12-plus-c2/chapter6_p12_plus_c2_cover_v1.jsonl.gz \
  --tail-workers 1 \
  --tail-source \
  data/processed/chapter6-p12-plus-c34/chapter6_p12_plus_c34_cover_v1.jsonl.gz \
  --tail-checkpoint \
  data/processed/chapter6-p12-plus-leafwise-tail/chapter6_p12_plus_leafwise_tail_v1.jsonl.gz
```
