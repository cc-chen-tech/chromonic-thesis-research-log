# Chapter 6 P10-count mixed P122+ C2/C3/C4 artifact

`chapter6_p10_split_c234_mixed_tail_cover_v2.jsonl.gz` contains the
authoritative 478-leaf count-resolved `P122+` exterior transport for all
P10-containing C2, C3, and C4 blocks over the physical `P2468` base cover.

```text
certificate id =
  chapter6-p10-split-c234-mixed-tail-cover-v2-p122
records                                      = 478
failed records                               = 0
raw bytes                                    = 744059
gzip bytes                                   = 127547
raw sha256 =
  acdafed8fedb72983dd5184b741f4f17ec4f7dc6a64ef25bed4a92fa591baaea
gzip sha256 =
  9e0f6723019f54d1a1acb2e65e3611f762c9d0e617bb006cb76ca4373e221ccd
```

Replay:

```bash
PYTHONPATH=src:. python \
  scripts/check_chapter6_wlc_p10_split_c34_mixed_tail_cover.py \
  --mode full \
  --workers 1
```

The replay verifies:

```text
maximum C2 exterior sector upper =    0.359952324327845
maximum complete C3 upper        =  516.508199618606
maximum complete C4 upper        = 2603.24614023623
mixed fourth-tensor target       = 2701.73608171408
```

Every record keeps `full_p2468_ball_enclosed=false`,
`continuum_source_enclosed=false`, and `continuum_coercivity=false`. The
artifact certifies the axisymmetric, zero-P10-base P10-containing exterior
transport only.
