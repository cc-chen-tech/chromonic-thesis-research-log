# Chapter 6 mixed fourth-response reduction

## Remaining mathematical object

The complete Arb cover encloses the fixed-mass fourth derivative on the
P2/P4/P6 ball, while the high-mode generator theorem encloses P8--L60 and all
even modes above L60 at operator level.  The missing bridge is now precise:
bound the fourth derivative blocks carrying at least one high-mode argument.

This note derives a sharp sufficient scalar target for that bridge.  It does
not claim that the target has already been met.

## Exact Taylor factor

Let `F` be the fixed-mass Legendre-transformed potential and let

```text
B(x) = P_L D^2 F(x) P_L
```

be the retained low response.  Taylor's integral identity is

```text
B(x) - B(0) - D B(0)[x]
  = integral_0^1 (1-t) D^2 B(tx)[x,x] dt.          (1)
```

Since `D^2 B` is the fixed-mass fourth response, the integral weight in (1) is
exactly

```text
integral_0^1 (1-t) dt = 1/2.                       (2)
```

The previous ledger charged the fourth response with coefficient one.  That
was safe but discarded a factor of two.

## Orthogonal low/high reduction

Split the interaction-energy space orthogonally as

```text
x = u + v,
u in span(P2,P4,P6),
v in span(P8,P10,...).
```

Suppose the pure-low fourth block is uniformly bounded by `a`, and all blocks
with at least one high argument are bounded by a common `b`.  Then

```text
||D^2 B[x,x]||
 <= a ||u||^2 + 2 b ||u|| ||v|| + b ||v||^2.
```

For `||u||^2+||v||^2<=r_E^2`, the sharp quadratic majorant is

```text
lambda_max([[a,b],[b,b]]) r_E^2.                  (3)
```

Combining (1)--(3), a sufficient condition for the remaining response budget
`A` is

```text
(r_E/2) lambda_max([[a,b],[b,b]]) <= A.            (4)
```

No fifth derivative is required: the mixed fourth block itself is the exact
missing object.

## Current numerical target

Using the already certified P246 ball and the post-length-tail allowance,

```text
r_E                                  = 0.012319963762320953
A                                    = 28.3361150295
a                                    = 754.80607229
quadratic eigenvalue ceiling 2 A/r_E = 4600.03220401710
```

Solving equality in (4) for `b` gives

```text
mixed fourth-response target b       = 2701.73608171408.
```

For comparison, subtracting the pure-low charge linearly and omitting the
Taylor factor gives only

```text
old triangle target                  = 1545.21002971855.
```

Thus the exact Taylor/orthogonality reduction enlarges the admissible mixed
bound by about 75 percent.

## Generator-scaled target

The authoritative generator bounds are

```text
E_full = 2.02922674792757,
E_high = 0.718335285742859.
```

If a symmetric fourth-response majorant is obtained in factorized form

```text
T_mixed <= P4 C_mix E_high E_full^3,
P4 = 4^4/4! = 10.6666666667,
```

then (4) closes whenever

```text
C_mix <= 42.1983300165.                            (5)
```

At the source, the Arb P2 diagonal fourth response and its actual direction
operator norm correspond to the diagnostic normalized polarized constant

```text
P4 * 0.685760092177 / 1.72402432615^4
  = 0.827994350328.
```

This comparison is not a proof of (5), because a single source direction does
not control the whole ball.  It shows that the target is not numerically
close to saturation; the remaining issue is a uniform mixed-sector theorem.

## Implemented gate

`evaluate_chapter6_wlc_mixed_fourth_response_target` computes the downward-
rounded positive root of (4), verifies the largest eigenvalue directly, and
keeps all certification flags false.

```bash
/usr/bin/python3 -m pytest -q tests/test_chapter6_wlc_low_tensor.py
```

## Claim boundary

Established:

- exact `1/2` Taylor integral factor;
- orthogonal low/high quadratic reduction;
- the sufficient mixed fourth-response target `2701.73608171408`;
- the factorized majorant target `C_mix<=42.1983300165`.

Still open:

```text
mixed_fourth_response_certified=0
finite_low_tensor_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

The next derivation should bound the normalized principal-projector part and
the exponentially decaying transverse-semigroup part separately, with at
least one insertion charged by `E_high` and the other three by `E_full`.
