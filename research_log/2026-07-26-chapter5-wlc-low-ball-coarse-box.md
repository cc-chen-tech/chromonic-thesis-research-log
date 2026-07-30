# Chapter 5 WLC: coarse P2468 ball-box audit

## Question

The source-center Hessian and fourth tensor do not by themselves control the
complete physical low-mode ball.  The first production attempt enclosed that
ball by one rectangular box,

```text
P2,P4,P6,P8 in [-R,R],
R = 0.00207509192075417,
```

and asked the source-bound Arb box engine to reconstruct all 35 fourth
directions throughout the box.

## Finite-tail attempt

With aggregate lengths evaluated through 180 plus an analytic remainder, the
authoritative calculation ran for about four hours under
`PYTHONWARNINGS=error`.  It ended fail closed:

```text
retained leaves                       = 1
failed leaves                         = 1
maximum quadratic tensor eigenvalue  = infinity
finite P2468 ball certified           = false.
```

No negative response eigenmode was produced.  The infinite value is the
cover ledger's sentinel for an unresolved cell, not a physical curvature.

## Exact-infinite diagnostic

The same one-box geometry was repeated with the finite-angular aggregate
resolvent, removing the length cutoff exactly.  It failed immediately at the
mass-susceptibility enclosure:

```text
failed leaf reason =
RuntimeError:P2468 box susceptibility contains zero.
```

The physical fixed-mass susceptibility at the source is positive.  The
message means that one uncorrelated four-dimensional interval box is too wide
for this interval extension; it does not mean that the susceptibility
vanishes somewhere in the physical ball.

### Artifact-binding correction

That diagnostic removed the aggregate-length cutoff inside each box, but the
multiplier Taylor jet used to centre the box still came from the earlier
finite-tail 35-direction checkpoint.  The jet is a valid enclosure, so the
failure above is reproducible and sound; however, its width is not the width
of the fully exact-infinite Taylor replay now in production.

The loader now binds `--exact-infinite-length` to both the exact-infinite box
evaluator and the separately signed exact-infinite multiplier checkpoint.
Consequently the result above excludes only the mixed
exact-length/finite-Taylor one-box route.  A fully exact one-box verdict must
wait for all 35 exact multiplier directions and must be rerun rather than
inferred from this diagnostic.

The checker now persists and prints every failed-leaf reason so later
refinement attempts cannot collapse distinct numerical failures into a bare
`infinity`.

## Consequence

The single-box route is not a completed low-ball certificate.  Blindly
repeating the same box at higher precision or with the same finite length
cutoff would not address the identified dependency width.

The active alternatives are:

1. subdivide until the susceptibility interval is positive, while accounting
   for the cost of 35 directions per retained leaf;
2. replace the full-box interval extension by a source-center Taylor or
   resolvent majorant whose remainder scales explicitly with the very small
   radius `R`;
3. use the exact-infinite 35-direction center tensor now in production to
   determine how much variation budget remains before choosing the cheaper
   rigorous route.

## Claim boundary

Established:

- a reproducible finite-tail failure of the one-box cover;
- an exact-infinite-length diagnosis with the legacy finite-tail multiplier
  Taylor enclosure;
- an artifact-binding fix that prevents this mixed ledger from being called
  the fully exact replay;
- fail-closed reporting with persistent failure reasons.

Not established:

```text
finite P2468 ball                 = false
low-response variation certified = false
continuum source                  = false
continuum angular error           = false
```

## Reproduction

```bash
PYTHONWARNINGS=error PYTHONPATH=src .venv/bin/python \
  scripts/check_chapter5_wlc_arb_low_ball_tube.py \
  --mode full --exact-infinite-length
```
