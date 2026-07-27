# Chapter 6 P12+ finite C2 cover artifact

`chapter6_p12_plus_c2_cover_v1.jsonl.gz` contains the authoritative
478-leaf finite `P12--P120` normalized C2 cover over the physical `P2468`
ball.

```text
certificate id =
  chapter6-p12-plus-c2-cover-quadratic-v1-prefix200-depth5
records                                      = 478
failed records                               = 0
raw bytes                                    = 660569
gzip bytes                                   = 33592
raw sha256 =
  ad1b742ff6214fe6b9326f92c0ebce3ce3740d8e3a8f68d6f0192043503c6068
gzip sha256 =
  c3f30549221dfe697969b77fbdf51b075c3a6502a5c49aedfc2847e3b75cac5f
maximum finite normalized C2 upper           = 12.3621765425837
normalized C2 target                         = 3290.09322860758
finite C2 margin factor                      = 266.141906101589
worst finite C2 leaf                         = 4.0.0.0
```

Replay:

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_p12_plus_c2_cover.py \
  --mode full \
  --workers 1 \
  --checkpoint \
  data/processed/chapter6-p12-plus-c2/chapter6_p12_plus_c2_cover_v1.jsonl.gz \
  --maximum-refinement-depth 5
```

An independent two-core run reproduced 152 overlapping leaves. All discrete
fields and closure flags agreed exactly. Numerical enclosure diagnostics
agreed within `1.24e-7` relative error, and the C2 upper bounds agreed within
`2.33e-8` relative error.

This artifact closes only the finite C2 block. The matched `P122+` angular
tail is certified separately in `../chapter6-p12-plus-leafwise-tail/`.
