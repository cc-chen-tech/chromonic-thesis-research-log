# Chapter 5 WLC: exact-infinite P12 multihigh replay

## Why the production tensor was repeated

The first complete repeated-P12 tensor used a finite aggregate sum through
length 180 plus an analytic tail.  Every interval was valid, but several
mixed diagonal rays were very wide.  For example,

```text
D_(P2+P4+P12)^4 F
  in [-4.24127391726, 7.30471081473].
```

This was sufficient for the unnormalized source-center sector target 46.5,
but it gave a repeated-degree normalized two-high constant above the
P12-and-higher comparison target.

The new replay uses the exact finite-angular resolvent for every annealed
aggregate length.  It has a separate source signature and checkpoint, so it
does not overwrite the original finite-tail certificate.

## Authoritative result

All 15 directions closed under `PYTHONWARNINGS=error`, with the aggregate
length cutoff removed:

```text
completed directions                   = 15/15
exactly two P12 arguments, Frobenius   = 12.5091990519
exactly three P12 arguments, Frobenius =  0.000201999491767
exactly four P12 arguments, Frobenius  =  0.00000795746172052
single-sector target                   = 46.5
```

The widest old ray becomes

```text
D_(P2+P4+P12)^4 F
  in [1.53171844202, 1.53171844340].
```

Its interval width decreases from about `11.546` to `1.38e-9`.  Thus the old
width was an interval-accumulation effect, not a divergent physical
response.

## Normalized comparison diagnostic

For the P12 interaction generator,

```text
q_12 = 2 rho_N (2*12+1) (-kappa_12)
     = 0.0613929685804009.
```

Dividing the three repeated-degree sectors by

```text
sqrt(binomial(4,k)) q_12^(k/2)
```

gives the rigorous single-degree upper diagnostics

```text
C2(P12 repeated) = 83.1831274183
C3(P12 repeated) =  0.00663960633
C4(P12 repeated) =  0.00211123847.
```

The P12-and-higher target constants are

```text
C2 target = 46.0138848889
C3 target = 87.7385228093
C4 target = 273.197110009.
```

The exact replay therefore closes C3 and C4 with very large margins, while
the present C2 enclosure remains above its target.

## Located source of the remaining C2 width

The 15-ray multihigh reconstruction subtracts the already certified pure-low
quartic `L(x)`.  That input still comes from the finite-length 35-direction
run.  Representative low-only data include

```text
D_P2^4 F in [0.536150623113, 2.76860420033].
```

Consequently, even point-like exact mixed P12 rays inherit the wider
pure-low interval during exact rational subtraction.  The present
`C2=83.18` is therefore not a no-go result for the model and not evidence of
a physical two-high divergence.  It is the rigorous upper bound obtained
with a mixed exact/finite-tail input ledger.

The next tightening step was therefore precise: repeat the 35 pure-low center
rays with the same exact-infinite aggregate resolvent, then reconstruct the
P12 two-high tensor against that sharper low input.  Repeating the 15 P12 rays
would add no information.

## Completed matched-precision replay

The 35 pure-low exact-infinite checkpoint is now complete.  Replaying the
same 15 P12 rays against that matched input gives

```text
exactly two P12 arguments, Frobenius   = 0.00195045698831
exactly three P12 arguments, Frobenius = 0.000201999491767
exactly four P12 arguments, Frobenius  = 0.00000795746172052

C2(P12 repeated) = 0.0129700639912
C3(P12 repeated) = 0.00663960633466
C4(P12 repeated) = 0.00211123847006.
```

All three constants are strictly below the predeclared P12-and-higher
single-sector targets.  In particular, the old `C2=83.18` upper bound has
collapsed by more than three orders of magnitude without changing the P12
production rays.  This confirms that the former obstruction was the
mixed-precision subtraction ledger, not a large repeated-P12 response.

## Claim boundary

Closed:

- exact annealed-length summation for all 15 P12 multihigh rays;
- exact annealed-length summation for all 35 pure-low rays used in the
  subtraction;
- repeated-P12 source-center sectors below the unnormalized target;
- repeated-P12 normalized C2, C3, and C4 below the P12+ targets;
- a reproducible resolution of the former C2 enclosure width.

Open:

```text
uniform all-degree C2/C3/C4 comparison  = false
mixed distinct high-degree pairs        = false
finite P2468 ball                        = false
continuum stationary source              = false
continuum angular error                   = false
```

## Reproduction

```bash
PYTHONWARNINGS=error PYTHONPATH=src .venv/bin/python \
  scripts/run_chapter5_wlc_quartic_directions_l400.py \
  --exact-infinite-length

PYTHONWARNINGS=error PYTHONPATH=src .venv/bin/python \
  scripts/run_chapter5_wlc_multihigh_directions_l400.py \
  --high-degree 12 --direction-index 0 --exact-infinite-length
```

The first command builds or replays the 35-ray matched pure-low ledger.  The
second command may be rerun without `--direction-index` after the 15-ray
checkpoint is complete to print the final normalized constants.
