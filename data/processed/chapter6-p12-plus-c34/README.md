# Chapter 6 P12+ finite C3/C4 cover artifact

`chapter6_p12_plus_c34_cover_v1.jsonl.gz` contains the authoritative
478-leaf finite `P12--P120` C3/C4 cover over the physical `P2468` ball.

```text
certificate id =
  chapter6-p12-plus-c34-cover-v1-prefix200-shared4
records                                      = 478
failed records                               = 0
raw bytes                                    = 737285
gzip bytes                                   = 64322
raw sha256 =
  5bc37556e2985645c77a6d6f5ba4ad76eeac3e38d657f1bee421909c320f1591
gzip sha256 =
  bc6bcf5110d768e5b23c9e1596c23097fff15979db923fb73891bb0438c38758
```

Replay:

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_p12_plus_c34_cover.py \
  --mode full \
  --workers 1 \
  --checkpoint \
  data/processed/chapter6-p12-plus-c34/chapter6_p12_plus_c34_cover_v1.jsonl.gz
```

This artifact closes only the finite C3/C4 cover. A global fixed-mass
`P122+` tail envelope exceeds the P12+ C4 target because it combines extrema
from different leaves. The correlated leafwise transport is closed in
`../chapter6-p12-plus-leafwise-tail/`.
