# Chapter 6 Arb block-matrix exponential jets

## Purpose

The remaining Chapter 6 outward problem requires validated derivatives of WLC
matrix exponentials for finite aggregate lengths `n<=200`.  This package
establishes the arithmetic primitive: Arb-enclosed block-Toeplitz exponential
jets through order four.

It does not yet solve the fixed-mass multiplier jet, sum the WLC finite-length
response, or control omitted angular directions.

## Identity

For

```text
B(t) = B_0 + B_1 t + ... + B_p t^p,
```

the upper block-Toeplitz matrix has block `B_(j-i)` in position `(i,j)`.  The
`(0,k)` block of its exponential is the coefficient of `t^k` in `exp(B(t))`.
For an affine path this is the `k`th directional derivative divided by `k!`.

The implementation applies the contour length before exponentiation, so it
returns coefficients of

```text
exp[n B(t)]
```

when the contour argument is the aggregate length `n`.

## Input enclosure

Each binary64 input `x` becomes an Arb ball centered at the round-trip decimal
rendering of `x` with radius at least

```text
ulp(x).
```

The source value is therefore contained even though the decimal center need
not equal the exact binary rational.  Nonfinite values and nonpositive ulp
counts are rejected before the optional backend is loaded.

`python-flint` is a `rigorous` optional dependency for Python 3.10 and newer.
The base package remains importable and testable on Python 3.9.  In contrast,
the authoritative Arb checker fails when the backend is absent rather than
silently replacing ball arithmetic by floats.

## Validation

At 128-bit Arb precision:

```text
scalar affine maximum output radius    = 3.18336749663e-16
scalar quadratic maximum output radius = 4.41749017876e-16
```

The scalar affine test checks all coefficient orders zero through four against

```text
exp(na) (ne)^k / k!.
```

The quadratic test checks

```text
[t^2] exp[n(a+bt+ct^2)]
 = exp(na) [nc + (nb)^2/2],
```

which would fail if the code incorrectly treated every upper block as a
repeated first derivative.

A noncommuting symmetric `2x2` generator was also compared with direct
128-bit Arb central differences:

```text
first derivative midpoint error  = 6.16573458956e-11
second derivative midpoint error = 1.06315095616e-11.
```

These errors are set by the finite-difference cross-check, not the block jet;
the Arb output radii remain at the binary-input enclosure scale.

## Test boundary

System Python without Flint:

```text
4 passed, 7 skipped
```

The skipped cases are exactly the optional Arb operations.  Under the isolated
Python 3.11 environment with `python-flint==0.8.0`, all ten applicable tests
pass and one missing-backend test skips.

## Claim boundary

Established:

```text
arb_backend_available=1
binary64_inputs_enclosed=1
block_jet_identity_enclosed=1
```

Not established:

```text
finite_length_interval_certified=0
finite_angular_interval_certified=0
finite_low_tensor_certified=0
finite_low_block_certified=0
low_projection_certified=0
source_specific_p2_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

The small prototype radii show that Arb's matrix exponential itself is not an
immediate obstruction.  They do not predict the width after adding a
fixed-mass multiplier, interval direction boxes, 200 lengths, and angular-tail
transfer.

## Next step

Build a scalar fixed-mass jet on top of the block primitive.  Recursively solve
the mass-series coefficients for `lambda_1,...,lambda_4`, proving at each order
that the mass susceptibility interval excludes zero and that the residual
coefficient contains zero.  Start with one `P2` direction, then expand to
`P2,P4,P6` before addressing the high-angular tail.
