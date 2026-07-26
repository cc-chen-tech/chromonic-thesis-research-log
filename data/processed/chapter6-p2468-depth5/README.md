# Chapter 6 P2468 depth-5 evidence bundle

This directory preserves the completed 128-bit Arb cover of the physical
P2468 energy ball.

## Files

```text
chapter6_p2468_ball_multiplier_v2_checkpoint.jsonl.gz
chapter6_p2468_ball_multiplier_v2_depth5.log
```

The checkpoint contains 547 unique evaluated cells.  The final adaptive cover
retains 478 leaves and has zero failed leaves.

## Integrity

```text
compressed checkpoint SHA-256
2229027821602c2ef265b705ad143ea334455451f1e22300241957d64be9d42b

uncompressed checkpoint SHA-256
716623da8c9c136e720820eb3adb72686b057094221ec2aeca07222c91395f19

run log SHA-256
74834448d5d3d7949e09d2b832bcec80ab7d885458e6c2d5dfc07df0d0d8ac60
```

The remote cell evaluation used commit `86ad4a5`, whose P2468 cell
implementation is an ancestor of the current branch.  Current changes to the
cover checker add a summary-level fixed-mass transport gate; they do not
change the recorded cell evaluator.

## Fast verification

```bash
PYTHONPATH=src:. python3 \
  scripts/check_chapter6_wlc_p2468_depth5_artifact.py
```

This verifies both hashes, every checkpoint record, the final remote summary,
and the current fixed-mass transport gate.

## Full replay

```bash
gzip -dc \
  data/processed/chapter6-p2468-depth5/chapter6_p2468_ball_multiplier_v2_checkpoint.jsonl.gz \
  > tmp/chapter6_p2468_ball_multiplier_v2_checkpoint.jsonl

PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_arb_p2468_ball.py \
  --mode full \
  --workers 1 \
  --maximum-depth 5 \
  --checkpoint tmp/chapter6_p2468_ball_multiplier_v2_checkpoint.jsonl
```

The replay reconstructs the authoritative source context and the complete
cover ledger but does not recompute cells already present in the checkpoint.

## Claim boundary

This bundle certifies the finite P2468 physical ball tube.  It does not by
itself certify the finite-low-plus-high tensor, the continuum source, or
continuum coercivity.
