# Chapter 6 finite P10-count C3/C4 cover artifact

`chapter6_p10_split_c34_cover_v1.jsonl.gz` contains the authoritative
478-leaf finite `P0--P120` P10-count C3/C4 cover over the physical `P2468`
ball.

```text
certificate id =
  chapter6-p10-split-c34-cover-v1-prefix200-depth5
records                                      = 478
failed records                               = 0
raw bytes                                    = 554608
gzip bytes                                   = 62227
raw sha256 =
  1744f2eb84ce5678f25f07936ccdef40f15b63d8b337be78d7772170e50fed30
gzip sha256 =
  1d78b0a02331906c6239183a991535b3c2f02e1d946a72d3287d99b6b796fb43
```

Replay:

```bash
PYTHONPATH=src:. python \
  scripts/check_chapter6_wlc_p10_split_c34_cover.py \
  --mode full \
  --workers 1 \
  --checkpoint \
  data/processed/chapter6-p10-split-c34/\
chapter6_p10_split_c34_cover_v1.jsonl.gz
```

The replay verifies

```text
maximum finite C3 combined upper =  516.440630515539
maximum finite C4 combined upper = 2602.89533387464
mixed fourth-tensor target       = 2701.73608171408
```

Both maxima occur on leaf `4.0.0.0`. This artifact closes only the finite
P10-containing C3/C4 blocks. Every record deliberately retains
`p122_mixed_exterior_enclosed=false`; the count-resolved `P122+` transport is
certified separately.
