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

All three values are below the corrected ceiling.  These samples were used
only as preflight checks; the complete result below comes from every retained
leaf.

## Authoritative atlas result

The production run completed all 81 initial cells without a failed leaf or an
adaptive split:

```text
retained leaf count                  = 81
failed leaf count                    = 0
maximum total Frobenius upper        = 39957.8916935803
uniform fourth-response ceiling      = 42744.4924770385
center cubic certified               = true
total Hessian variation upper        = 0.0904922138002833
remaining variation margin lower     = 0.00599956051478569
finite P2468 ball certified          = true.
```

The worst retained cell is `0.0.2.0`, with bounds

```text
P2 in [-R,-R/3]
P4 in [-R,-R/3]
P6 in [ R/3,R]
P8 in [-R,-R/3].
```

Substituting the atlas maximum into

```text
R C3 + R^2 C4 / 2
```

therefore closes the complete finite-L400 retained-low Hessian-variation
gate.  The result uses the exact aggregate-length resolvent and does not
contain a chain-length cutoff.

## Claim boundary

Closed:

```text
complete finite-L400 P2468 ball = true
finite-L400 Hessian variation   = true
aggregate length cutoff removed = true
```

Still open:

```text
retained modes P10--P400        = false
degrees above L400              = false
continuum stationary source     = false
continuum coercivity             = false
```

In particular, `maximum_quadratic_tensor_eigenvalue=64448.0038529184` is the
separate Chapter 6 sector majorant.  It is not the norm used by the Chapter 5
retained-low Taylor theorem and does not negate the total-Frobenius
certificate above.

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
