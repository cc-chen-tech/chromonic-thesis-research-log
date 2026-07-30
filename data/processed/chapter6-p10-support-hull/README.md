# Chapter 6 P10 support-hull artifact

`chapter6_p10_support_hull_cover_v1.jsonl.gz` contains one exact passing
record for each of the 478 certified P2468 source leaves. The finite P10
response uses six disjoint support classes of sizes `(3, 6, 1, 1, 6, 3)`;
the matched P122+ exterior contribution is then added on the same leaf.

```text
certificate id = chapter6-p10-support-hull-cover-l120-p122-v1
records                                      = 478
failed records                               = 0
duplicate source keys                        = 0
foreign source keys                          = 0
raw sha256 =
  4b3e3e9a108a7ee83bc173dcfc44642c13fb28376bf3c47462b58debed630147
gzip sha256 =
  452a2a41f80edf58c11c039bab8caf04cca9af5a0f15355098150e571213e93b
maximum finite P10 Frobenius upper           = 1235.07611319858
maximum exterior P10 Frobenius upper         =   48.914993616311
maximum complete P10 Frobenius upper         = 1277.51922929737
maximum-complete leaf                        = 4.0.0.0
mixed fourth-tensor target                   = 2701.73608171408
minimum target margin factor                 =    2.114830070464
```

Replay:

```bash
PYTHONPATH=src:. .venv/bin/python \
  scripts/check_chapter6_wlc_p10_support_hull_cover.py \
  --mode full \
  --workers 1 \
  --checkpoint \
  data/processed/chapter6-p10-support-hull/chapter6_p10_support_hull_cover_v1.jsonl.gz
```

The artifact closes only the exactly-one-high P10 response over the
axisymmetric P2468 base ball at zero P10 base coordinate. It does not enclose
a nonzero P10 base, a nonzero P12-or-higher base, a continuum source,
continuum coercivity, or full-sphere arbitrary orientation.
