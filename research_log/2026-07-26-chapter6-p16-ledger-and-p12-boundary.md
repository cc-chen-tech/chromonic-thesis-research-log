# Chapter 6 P16+ multihigh closure and the P12+ boundary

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

## Why the current P12+ tail remains open

After adding the `P122+` angular exterior block, the all-chain-length
majorant, and the fixed-mass Schur correction, the global envelope gives

```text
fixed-mass P122+ C2 tail upper               =     0.439731945731296
complete fixed-mass P12+ C3 upper            =  1321.28066710326
complete fixed-mass P12+ C4 upper            = 27729.3510156260
normalized C4 target                         = 24039.4615733048
C4 margin factor                             =     0.866931994180394
```

Thus the P12+ C4 budget is not closed. This is not a failure of the finite
P12--P120 cover. The loss appears when one global tail calculation combines
the worst response leaf with the minimum spectral gap and maximum generator
displacement from other leaves.

The next controlled refinement is a leafwise or clustered tail transport:
evaluate the tail/Schur majorant with each leaf's correlated stability and
multiplier data, then maximize the final total. The claim must remain open
until that union calculation is complete.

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
  scripts/check_chapter6_wlc_p12_plus_fixed_mass_tail.py \
  --mode full \
  --workers 1 \
  --checkpoint \
  data/processed/chapter6-p12-plus-c34/chapter6_p12_plus_c34_cover_v1.jsonl.gz
```
