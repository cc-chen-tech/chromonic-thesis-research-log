# Chapter 5 WLC: finite-L400 low-ball atlas

## Objective

The central finite-L400 cell is not the complete physical
`P2,P4,P6,P8` energy ball.  The production atlas therefore covers the closed
four-ball by source-bound rectangular cells, evaluates every aggregate length
exactly in the degree-100 projection, and lifts each closed cell to the
authoritative degree-400 source with the signed multiplier-difference bridge.

## Correct budget

The historical scalar `B/R = 46.5` is not the fourth-tensor ceiling at an
ordered source because the center cubic tensor is nonzero.  The finite-ball
Taylor inequality is

```text
||D2F(h)-D2F(0)|| <= R C3 + R^2 C4 / 2.
```

With

```text
R  = 0.00207509192075417
C3 = 2.15062450208
B  = 0.0964917743151,
```

directed inversion gives

```text
C4 <= 42744.4924770385.
```

Every retained atlas cell is therefore judged by its complete fourth-tensor
Frobenius upper bound.  The separate Chapter 6 low/high sector majorant is
not imposed on this Chapter 5 retained-low Taylor problem.

## Cell solver

Each cell:

1. encloses the scalar mass multiplier over a complete domain;
2. recenters that scalar domain at most twice using the midpoint of a failed
   Newton image, while still requiring strict final interval inclusion;
3. reconstructs all 35 fourth directions in the degree-100 projection;
4. encloses the degree-400 multiplier root and all signed
   `lambda_400-lambda_100` coefficients through order four;
5. returns the projected tensor plus only the signed degree-400 correction.

The sign-erasing full positive majorant is skipped in atlas workers because
its rigorous no-go is already recorded and it cannot improve the certificate.

## Resumable cover

The authoritative checker uses a process pool and an append-only JSONL
checkpoint.  A cell result is flushed immediately.  Restarting the checker
replays matching certificate records and evaluates only missing cells.
Failed cells are split along the widest interaction-weighted coordinate until
the declared depth limit.

The initial production grid is `3,3,3,3`; the checkpoint identifier binds the
degree-100 projection, exact aggregate-length sum, degree-400 signed lift,
128-bit precision, and multiplier-domain radius `0.006`.

## Preliminary cells

Before launching the atlas:

```text
cell [0,R/2]^4:
  projected total Frobenius upper = 14489.4919142

cell [R/3,R]^4:
  projected total Frobenius upper = 39333.8713979
  L400 signed correction upper    = 6.14227010135e-9

cell [-R,-R/3]^4:
  projected total Frobenius upper = 39957.5367824
```

All three values are below the corrected ceiling.  These samples do not prove
the complete atlas; only a zero-failure replay of every retained leaf can do
so.

## Claim boundary

Until the production replay completes:

```text
complete finite-L400 P2468 ball = false
degrees above L400              = false
continuum stationary source     = false
continuum coercivity             = false
```

## Reproduction

```bash
PYTHONPATH=src PYTHONWARNINGS=error .venv/bin/python \
  scripts/check_chapter5_wlc_arb_low_ball_tube.py \
  --mode full \
  --exact-infinite-length \
  --initial-counts 3,3,3,3 \
  --maximum-depth 2 \
  --workers 4 \
  --checkpoint .chapter5-checkpoints/l400-low-ball-atlas.jsonl
```
