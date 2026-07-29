# Chapter 6 P10-count mixed P122+ tail artifact

`chapter6_p10_split_c34_mixed_tail_cover_v1.jsonl.gz` contains the
authoritative 478-leaf count-resolved `P122+` tail transport for the
P10-containing C3/C4 blocks over the physical `P2468` base cover.

```text
certificate id =
  chapter6-p10-split-c34-mixed-tail-cover-v1-p122
records                                      = 478
failed records                               = 0
raw bytes                                    = 683501
gzip bytes                                   = 113076
raw sha256 =
  7451c3846925fbe7bd98f349d9908b3feec34c6ea4b99a51ac5b04960dece487
gzip sha256 =
  fdd710692729acee839551d0ee1dbb92321996284fc2f392771c916a57f42370
```

Replay:

```bash
PYTHONPATH=src:. python \
  scripts/check_chapter6_wlc_p10_split_c34_mixed_tail_cover.py \
  --mode full \
  --workers 1
```

The replay verifies

```text
maximum complete C3 combined upper =  516.508199617991
maximum complete C3 leaf           = 4.0.0.0
maximum complete C4 combined upper = 2603.24614022617
maximum complete C4 leaf           = 2.0.3.0
mixed fourth-tensor target         = 2701.73608171408
C4 absolute margin                 =   98.4899414879105
```

Every record keeps `full_p2468_ball_enclosed=false`,
`continuum_source_enclosed=false`, and `continuum_coercivity=false`. The
artifact certifies the axisymmetric, zero-P10-base, P10-containing C3/C4
sector only.
