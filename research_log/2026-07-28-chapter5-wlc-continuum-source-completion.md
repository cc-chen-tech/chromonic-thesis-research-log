# Chapter 5 WLC: continuum stationary-source completion

## Result

At the baseline

```text
beta = 1, J = 0, d = 1, U = 0, l_p = 10,
```

the axisymmetric annealed WLC--Onsager stationary equation has a
continuum-angular solution inside a certified low/high rectangle around the
authoritative finite-`L400` approximation.  The solution is locally unique
inside that rectangle.

This closes the stationary-source gate only.  It does not prove full-sphere
coercivity, finite-wavevector stability, global phase selection, or the
absence of disconnected competing phases.

## Block decomposition

Split the interaction-energy perturbation into

```text
low  = span(P2,P4,P6,P8),
high = closure(span(P10,P12,...)).
```

For the positive fixed-mass response `B`, the retained-low block at the
source satisfies

```text
||B_LL(0)|| <= 0.5753919033964776 < 1.
```

This number is replayed from the complete ten-direction Arb Hessian
checkpoint.  The checker verifies both its composite source/evaluator hash
and its independent direction-design hash before reconstructing the
symmetric interval matrix.

On the declared tensor rectangle

```text
||u_low||  <= 0.00135,
||u_high|| <= 0.00170,
```

the completed mixed Taylor sectors are

```text
complete one-high cubic upper   = 24.5715058355832
complete one-high quartic upper = 2610.61112226682
complete two-high quartic upper = 1075.51151744578.
```

The retained-low fourth tensor is replayed from the complete 81-cell
source-bound atlas:

```text
low cubic upper   = 2.15062450208
low quartic upper = 39957.8916935803.
```

## Complete high-block response

The fixed-mass high response is a covariance Schur complement and is
positive semidefinite.  Therefore

```text
||B_HH|| <= trace(B_HH).
```

The checker encloses each normalized diagonal response for the explicit even
degrees `P10,...,P120`, multiplies it by the corresponding squared physical
generator weight, and then adds a projection-exterior response times the
complete infinite high-sector weight sum.  Directed arithmetic gives

```text
explicit P10--P120 diagonal trace = 0.00872829843898183
projection-exterior trace         = 0.0310522183978657
complete high response            = 0.0397805168368475.
```

This is a bound for the full `P10+` Hilbert block, not the earlier
`P102+` tail diagnostic.

## Residual ledger

The cached binary64 center is not treated as an exact root.  Its complete
finite-modal residual is recomputed as

```text
max finite coordinate residual = 3.1772238297386817e-12.
```

The low four-dimensional residual is bounded by twice this number.  The
finite high residual is bounded by the square root of its dimension times
the same maximum.  The continuum `L>400` Sobolev tail is independently
recomputed from the same cached source:

```text
low residual upper     = 6.354447659477364e-12
Sobolev tail upper     = 0.001106842650178585
complete high residual = 0.0011068426946597189.
```

Thus no numerical root defect is silently set to zero.

## Radii theorem

For low displacement `u` and high displacement `v`, the certified Taylor
ledger gives

```text
delta <= C3_low |u| + C3_high |v|
       + (C4_low/2) |u|^2
       + C4_one_high |u||v|
       + (C4_two_high/2) |v|^2.
```

Choose the predeclared radii

```text
r_low  = 0.001195,
r_high = 0.001695.
```

Their Euclidean norm is `0.00207389729736`, below the certified working
radius `0.00207509192075417`.  The total low-block variation bound is below
`0.079582`.  The directed two-block Newton majorant then gives

```text
weighted contraction upper = 0.726638001830066
low invariance slack lower  = 0.000326667572847630
high invariance slack lower = 0.000327836933876875.
```

Both image inequalities are strict.  Banach's fixed-point theorem therefore
encloses one stationary source in the rectangle and makes it unique there.

## Claim boundary

Closed:

- the baseline axisymmetric continuum-angular stationary source;
- local uniqueness inside the declared low/high rectangle;
- the complete `P10+` high response on that rectangle;
- all finite-root and `L>400` residual charges used by the radii theorem.

Still open:

```text
continuum full-sphere / biaxial coercivity = false
Goldstone-quotient transfer               = false
all-q spatial stability                   = false
disconnected competing phases             = not excluded
all-persistence source theorem             = not proved
```

## Reproduction

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONWARNINGS=error \
PYTHONPATH=src \
.venv/bin/python scripts/check_chapter5_wlc_high_cubic_pilot.py --mode full
```

The authoritative run completed with exit code zero and printed

```text
angular_projection_tail_enclosed=1
high_block_on_ball_enclosed=1
source_radii_closed=1
continuum_source_enclosed=1
check=passed: Chapter 5 continuum stationary source enclosed
```
