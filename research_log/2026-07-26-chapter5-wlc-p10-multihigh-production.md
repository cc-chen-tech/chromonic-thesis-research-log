# Chapter 5 WLC: authoritative P10 multihigh production tensor

## Result

At the Chapter 5 baseline source

```text
l_p = 10
rho_N = 2.365513476625477
retained source degree = P100
aggregate propagator degree = L400,
```

the source-center fourth response is now complete in the frame

```text
(P2, P4, P6, P8, P10).
```

The 35-direction pure-low tensor and the 20-direction one-P10 tensor were
already closed.  The production sweep evaluated the remaining 15 diagonal
rays, with every fixed-mass Arb jet closed under `PYTHONWARNINGS=error`.
A fresh source-signature replay gives

```text
completed directions                   = 15/15
exactly two P10 arguments, Frobenius   = 16.5298562145
exactly three P10 arguments, Frobenius =  0.842401852997
exactly four P10 arguments, Frobenius  =  0.00104717120666
declared single-sector target          = 46.5
every P10 center multihigh sector      = closed.
```

The tightest repeated-P10 channel is the two-high sector, with margin

```text
46.5 / 16.5298562145 = 2.81309.
```

This is a strict source-center enclosure, not a statement that the sector is
negligible.

## Representative intervals

The pure high and widest mixed rays are

```text
D_P10^4 F
  in [-0.000959708990194, 0.00104717120666]

D_(P2+P4+P10)^4 F
  in [-4.79378213966, 7.51199074974]

D_(P2+P6+P10)^4 F
  in [-2.91198744904, 4.84000740107].
```

These interval widths are preserved through exact rational reconstruction;
no midpoint fit or sign assumption is used.

## Checkpoint compatibility

The production jobs began before the separate exact-infinite-length replay
mode was added.  The default finite-tail source signature is therefore pinned
by a regression test to its original `v1` digest.  A fresh run confirmed that
the completed checkpoint and current reader signatures agree.  The new exact
mode uses a distinct checkpoint and cannot overwrite these data.

## Claim boundary

Closed:

- all 70 source-center tensor components in the
  `(P2,P4,P6,P8,P10)` frame;
- the complete repeated-P10 two-, three-, and four-high Frobenius sectors;
- strict positivity of the declared source-center sector budgets.

Still open:

```text
P10 response over the finite P2468 ball = false
mixed P10/P_l high sectors              = false
uniform all-degree high comparison      = false
continuum stationary source             = false
continuum angular error                 = false
```

In particular, the repeated-P10 result does not replace a comparison for
distinct high degrees.

## Reproduction

```bash
PYTHONWARNINGS=error PYTHONPATH=src .venv/bin/python \
  scripts/run_chapter5_wlc_multihigh_directions_l400.py \
  --high-degree 10 --direction-index 0
```

The replay is read-only once all 15 directions are present and fails closed
if the source, direction design, or runtime signature differs.
