# Chapter 6 resumable P2468 ball cover

## Execution status

The authoritative P2468 adaptive cover is running on a two-core remote
worker.  At the time-stamped inspection on 2026-07-25, its append-only
checkpoint contained:

```text
unique evaluated cells = 196
numerically closed      = 196
runtime errors          = 0
quadratic-gate passes   = 141
cells requiring split  = 55
depth counts            = {0: 127, 1: 38, 2: 24, 3: 7}.
```

Two of the seven evaluated depth-3 cells still exceed the correlated
quadratic gate:

```text
leaf 0.1.0.0/0/0/0:
  pure P246 upper = 2122.27748383
  mixed P8 upper  = 2591.82124334

leaf 1.1.0.0/0/0/0:
  pure P246 upper = 2016.14191115
  mixed P8 upper  = 2456.22734212.
```

Both cells have closed Arb evaluations and enclosed aggregate length tails.
Their failure is the correlated tensor budget, not an interval-Newton or
runtime failure.  Therefore a run capped at depth 3 cannot be promoted to a
complete P2468 ball certificate.

## Resumable depth control

The checker now accepts

```bash
--maximum-depth N
```

with `N>=3`.  The checkpoint is keyed by the exact hexadecimal coordinate
bounds, so a deeper run reuses every previously evaluated cell and schedules
children only for cached cells that still fail the quadratic gate.  No
completed Arb cell needs to be recomputed merely because the maximum depth is
increased.

The intended continuation is

```bash
PYTHONPATH=src:. .venv/bin/python \
  scripts/check_chapter6_wlc_arb_p2468_ball.py \
  --mode full \
  --workers 2 \
  --maximum-depth 5 \
  --checkpoint tmp/chapter6_p2468_ball_checkpoint.jsonl
```

Depth 5 is a computational allowance, not a claim that every branch will
require or pass at that depth.

## Verification

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python -m pytest -q \
  tests/test_chapter6_wlc_arb_p2468_ball.py \
  tests/test_check_chapter6_wlc_arb_p2468_ball.py
```

The focused suite reports `10 passed`.

## Claim boundary

Established:

- all 196 inspected checkpoint cells are unique and numerically closed;
- 141 currently pass the correlated quadratic gate;
- the two known terminal depth-3 obstructions are explicitly localized;
- deeper runs can reuse the append-only checkpoint.

Not established:

```text
complete_p2468_ball_cover=0
finite_low_tensor_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

The current remote process remains partial computation evidence until all
retained leaves pass and the final checkpoint is replayed by the authoritative
checker.
