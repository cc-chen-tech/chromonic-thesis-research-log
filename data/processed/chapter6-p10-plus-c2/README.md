# Chapter 6 P10+ finite C2 cover artifact

`chapter6_p10_plus_c2_cover_v1.jsonl.gz` contains the authoritative
478-leaf finite `P10--P120` normalized C2 cover over the physical `P2468`
ball.

```text
certificate id =
  chapter6-p10-plus-c2-cover-quadratic-v1-prefix200-depth5
records                                      = 478
unique source keys                           = 478
failed records                               = 0
raw bytes                                    = 662383
gzip bytes                                   = 32438
raw sha256 =
  e4a9cd2e89adc089375706b7b29255ba608c9674e2fa7849fbacb6887ebdbb9b
gzip sha256 =
  17dfd9ae66df0bad970a9555cf4600f23651b81c1dd96fa5beeff474d07a0c74
high generator square sum Q10+               = 0.406354481591612
maximum finite normalized C2 upper           = 38.2085580754722
normalized C2 target                         = 2714.32748157262
finite C2 margin factor                      = 71.0397779526539
worst finite C2 leaf                         = 4.0.0.0
minimum projected spectral gap               = 0.176772957039595
```

Replay:

```bash
PYTHONPATH=src:. .venv/bin/python \
  scripts/check_chapter6_wlc_p10_plus_c2_cover.py \
  --mode full \
  --workers 1 \
  --checkpoint \
  data/processed/chapter6-p10-plus-c2/chapter6_p10_plus_c2_cover_v1.jsonl.gz \
  --maximum-refinement-depth 5
```

The replay performs no leaf recomputation. It verifies that the compressed
artifact contains exactly the 478 keys retained by the certified depth-5
`P2468` cover.

This artifact closes only the finite-angular P10+ C2 block. It does not
close the `P122+` fixed-mass tail, the P10-count C3/C4 cover, a nonzero-P10
base ball, the continuum source, or continuum coercivity.
