# Chapter 6 all-degree C2 cover artifact

`chapter6_all_degree_c2_cover_v1.jsonl.gz` contains the authoritative
478-leaf `P16--P120` quadratic-response cover over the physical `P2468`
ball.

```text
certificate id =
  chapter6-all-degree-c2-cover-quadratic-v1-prefix200-depth5
records                                      = 478
failed records                               = 0
raw bytes                                    = 656770
gzip bytes                                   = 31295
raw sha256 =
  7d532be6bf8892fcbb5bef13735c35a6beb724c6b3560be4511ffdac5e1051d7
gzip sha256 =
  3d0ee78163fa13e98064bcda6934bc8b2a8c8d4635ccb709ae944d49c39e1122
```

Replay:

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_all_degree_c2_cover.py \
  --mode full \
  --workers 1 \
  --checkpoint \
  data/processed/chapter6-all-degree-c2/chapter6_all_degree_c2_cover_v1.jsonl.gz
```

The compressed artifact is replay-only. New records must first be written to
an uncompressed checkpoint.
