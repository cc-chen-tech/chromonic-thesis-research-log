# Chapter 6 P10 one-high leafwise artifact

`chapter6_p10_one_high_leafwise_v3.jsonl.gz` contains the authoritative
478-leaf transport of the matched finite `L120` P10 one-high response and
the `P122+` angular projection exterior over the physical `P2468` ball.

```text
certificate id =
  chapter6-p10-one-high-leafwise-cover-l120-p122-v3
records                                      = 478
failed records                               = 0
raw bytes                                    = 518615
gzip bytes                                   = 44688
raw sha256 =
  be2c0849ab1282c477857ebc05a0d4f0b967c7abf00abe8e3450f2fc7d14f878
gzip sha256 =
  f18d26a4e4b1315d9201c7f229271f852ef09e49b0916d95f11bfb5367fcf361
maximum finite P10 Frobenius upper           = 2116.55725012599
worst finite P10 leaf                        = 4.0.0.0
maximum P122+ exterior Frobenius upper       = 48.9149936170135
worst exterior leaf                          = 0.1.1.0/0/0/0
maximum combined P10 Frobenius upper         = 2159.00036622478
worst combined leaf                          = 4.0.0.0
mixed fourth-tensor target                   = 2701.73608171408
target margin factor                         = 1.25138287328701
minimum projected spectral gap               = 0.176772956602113
```

The finite response uses two entrywise Arb coefficient hulls: one contains
the ten normalized cubic common paths with no `P8` component, and the other
contains the ten paths with a nonzero `P8` component. Interval inclusion
gives one response bound per group. The exact rational cubic reconstruction
then assigns the group bound to every direction it contains and reconstructs
the fixed-slot Frobenius bound. The factor of two embeds that cubic norm into
the symmetric fourth tensor.

The finite and exterior terms are added on each leaf before taking the
maximum. This preserves the correlation between response, spectral gap,
generator displacement, multiplier displacement, and exterior tail.

Replay:

```bash
PYTHONPATH=src:. .venv/bin/python \
  scripts/check_chapter6_wlc_p10_leafwise_cover.py \
  --mode full \
  --workers 1 \
  --checkpoint \
  data/processed/chapter6-p10-one-high-leafwise/chapter6_p10_one_high_leafwise_v3.jsonl.gz
```

This artifact proves the P10 one-high sector over the `P2468` base ball at
zero P10 base coordinate. It does not enclose a nonzero-P10 five-dimensional
base ball, the remaining P10 multihigh sectors, the continuum source, or
continuum coercivity.
