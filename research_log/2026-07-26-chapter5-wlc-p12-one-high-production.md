# Chapter 5 WLC: authoritative P12 one-high production tensor

## Result

The source-specific `l_p=10`, retained-`P100`, aggregate-`L400` production
sweep is complete for one energy-normalized `P12` argument and three
arguments in the retained `(P2,P4,P6,P8)` frame.

All 20 exact cubic interpolation directions closed their fixed-mass
multiplier and correlated all-length Arb response under
`PYTHONWARNINGS=error`.  The complete exact-rational replay gives

```text
completed directions                    = 20/20
one-high low-sphere absolute upper       = 0.00860159236699
one-high low cubic Frobenius upper       = 0.00356390672070
symmetric high-slot count                = 4
complete P12 one-high Frobenius upper     = 0.00712781344139
uniform fourth-response target           = 46.5
P12 center one-high budget positive      = true
```

The target margin factor is approximately

```text
46.5 / 0.00712781344139 = 6.52e3.
```

The Frobenius reconstruction includes every mixed low coefficient.  It is
therefore stronger than the previously stored pure-axis and partial-direction
values.  The factor two between the fixed-high-slot cubic norm and the full
one-high fourth-tensor sector restores the four possible symmetric positions
of `P12`.

## Representative enclosed directions

```text
D_P12 D_P2^3 F
  in [-7.95360089825e-05,-6.69971579299e-05]

D_P12 D_(P2+P4)^3 F
  in [0.00308473573747,0.00312020790264]

D_P12 D_(P2+P4+P6)^3 F
  in [0.0104228954914,0.0104803317736].
```

Every displayed interval belongs to the same signed L400 source and runtime
checkpoint.  No values from the different Chapter 6 ordered source are used.

## Claim boundary

Closed:

- all 20 source-center `P12` one-high/three-low directions;
- the exact cubic coefficient reconstruction;
- the complete symmetric one-high Frobenius sector;
- a positive source-center budget against the declared coefficient ceiling.

Still open:

```text
P12 two-/three-/four-high sectors       = false
P12 response over the finite low ball   = false
uniform P12+ normalized comparison      = false
finite P2468 ball                       = false
continuum stationary source             = false
continuum angular error                  = false
```

In particular, the large numerical margin for one degree is not a theorem
for all even degrees `l>=12`.  That promotion requires the separate
factorized high-tail comparison.

## Reproduction

```bash
PYTHONWARNINGS=error PYTHONPATH=src .venv/bin/python \
  scripts/run_chapter5_wlc_one_high_p10_directions_l400.py \
  --high-degree 12 --direction-index 0
```

The completed checkpoint is read-only replayed, source/design/runtime
signatures are checked, and the tensor is reconstructed without rerunning a
finished direction.
