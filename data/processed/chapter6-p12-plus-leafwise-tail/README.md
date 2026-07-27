# Chapter 6 P12+ leafwise fixed-mass tail artifact

`chapter6_p12_plus_leafwise_tail_v1.jsonl.gz` contains the authoritative
478-leaf transport of the `P122+` angular tail, infinite-chain-length
majorant, and fixed-mass Schur correction over the physical `P2468` ball.

```text
certificate id =
  chapter6-p12-plus-leafwise-fixed-mass-tail-v1
records                                      = 478
failed records                               = 0
raw bytes                                    = 583058
gzip bytes                                   = 62066
raw sha256 =
  a60d4e8f19c5facf1e0589817cf85fe3bb4523d28131b41fc3ecf9b118b0ea53
gzip sha256 =
  7ffcf32c6ca42ea35534d21a004197c2657cdf4a85db5014d9be7aada6050c2f
maximum fixed-mass P122+ C2 tail upper        = 0.438334344202105
worst fixed-mass P122+ C2 tail leaf           = 0.1.1.0/0/0/0
maximum complete fixed-mass P12+ C3 upper    = 1316.63624752229
worst complete C3 leaf                        = 4.0.0.0
maximum complete fixed-mass P12+ C4 upper    = 23159.9846443977
worst complete C4 leaf                        = 2.0.3.0
normalized C4 target                         = 24039.4615733048
C4 margin factor                             = 1.03797398583854
```

Replay:

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_p12_plus_leafwise_tail.py \
  --mode full \
  --workers 1 \
  --source \
  data/processed/chapter6-p12-plus-c34/chapter6_p12_plus_c34_cover_v1.jsonl.gz \
  --checkpoint \
  data/processed/chapter6-p12-plus-leafwise-tail/chapter6_p12_plus_leafwise_tail_v1.jsonl.gz
```

The tail is transported separately on each low-mode leaf before the final
maximum is taken. This preserves the correlation between response,
stability, displacement, and multiplier bounds. The artifact certifies the
infinite chain-length sums through the scalar length-moment majorant.

This artifact does not close the finite `P12--P120` C2 cover, the continuum
source problem, or continuum coercivity.
