# Chapter 6 enriched all-degree C3/C4 cover

This directory stores the replayable 478-leaf certificate used to transport
the structured `P122+` angular tail and the fixed-mass Schur correction over
the complete physical `P2468` ball.

Artifact:

```text
chapter6_all_degree_c34_cover_enriched_v3.jsonl.gz
certificate id:
  chapter6-all-degree-c34-cover-v3-prefix200-shared4-enriched
records: 478
failed records: 0
uncompressed bytes: 739382
```

SHA-256:

```text
uncompressed:
  9f2e27f4f74f092249f7b6230d034412a5a4735789499bb94387b8f8021b731e
compressed:
  ce14bccca77ea41f09015a38e38c7e85ee673f6545b1625a70c3e90f8a7c8b98
```

The cover checker reads the compressed artifact directly:

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_all_degree_c34_cover.py \
  --mode full \
  --workers 1 \
  --checkpoint \
  data/processed/chapter6-all-degree-c34/chapter6_all_degree_c34_cover_enriched_v3.jsonl.gz
```

Compressed checkpoints are replay-only. New leaves must be written to an
uncompressed JSONL checkpoint.
