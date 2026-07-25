# Chapter 6 WLC: correlated all-length one-high identity

## Purpose

The dimension-free transverse theorem proves that an independent absolute
bound cannot fit the remaining fourth-response budget.  The correct next
step is to preserve the all-length and fixed-mass cancellations before taking
norms.

## Sum all lengths first

Let

```text
B = exp(G-lambda I)
R = (I-B)^(-1).
```

The annealed aggregate sum is

```text
sum_(n>=1) B^n = B R = R-I.                          (1)
```

For one high angular direction `h`, differentiation of the resolvent gives

```text
D_h R = R (D_h B) R,
```

and therefore

```text
D_h sum_(n>=1) B^n = R (D_h B) R.                   (2)
```

Equation (2) is exact.  It sums every chain length and retains the signed
principal/transverse cancellation inside the two resolvent factors.  It also
avoids the geometric-moment majorants that made the generic semigroup bound
too large.

## Eliminate high multiplier derivatives

Write the fixed-mass free energy along a field coordinate as

```text
F(f) = A(f,lambda(f)) + rho lambda(f),
```

where stationarity is

```text
A_lambda = -rho.
```

The envelope theorem gives

```text
D_h F = A_h.                                         (3)
```

Applying three common derivatives `f` to (3) yields

```text
D_f^3 D_h F =
    A_hfff
  + 3 A_hfflambda lambda_f
  + 3 A_hflambdalambda lambda_f^2
  + A_hlambdalambdalambda lambda_f^3
  + 3 A_hflambda lambda_ff
  + 3 A_hlambdalambda lambda_f lambda_ff
  + A_hlambda lambda_fff.                            (4)
```

Only the pure-common derivatives

```text
lambda_f, lambda_ff, lambda_fff
```

occur.  No multiplier derivative containing `h` is required.

## Arb correlated kernel

The existing P2468 Arb cells already enclose the pure-common multiplier jet.
For each high direction, form the Fréchet derivative of the one-step
transfer:

```text
D_h exp(A)
```

as the upper-right block of

```text
exp([[A,H],
     [0,A]]).
```

This construction is now implemented as

```text
evaluate_chapter6_arb_correlated_one_high_jet.
```

It accepts the four Arb Taylor coefficient blocks of the already substituted
common path

```text
G(f)-lambda(f) I
```

and one Arb high-direction matrix.  It then:

1. builds the doubled matrix coefficients;
2. evaluates the block-Toeplitz exponential through common order three;
3. extracts the Taylor series of `B` and `D_h B`;
4. forms the Arb inverse series `R=(I-B)^(-1)`;
5. evaluates the order-three coefficient of `R(D_hB)R`;
6. multiplies by `3! z/rho`.

The commuting exact test gives

```text
D_h D_f^3 F/rho =
0.00993392651805793...
```

inside the returned Arb ball.  The kernel certifies the infinite finite-modal
length sum whenever the supplied spectral-gap lower bound is positive.

This is the required low-level interface for a P10/P12 base-cell enclosure
and later diffusion-localized P14-and-higher control.

## One-high tensor reconstruction

For fixed high direction `h`, the map

```text
f -> D_h D_f^3 F
```

is a symmetric cubic form on the four-dimensional P2468 base space.  It has

```text
binomial(4+3-1,3) = 20
```

independent components.  The exact rational constructor

```text
chapter6_symmetric_cubic_frame(4)
```

now supplies a minimal 20-direction frame.  Its Arb reconstruction multiplies
normalized directional responses by `||f||^3`, applies the exact rational
inverse, and returns the correctly multiplicity-weighted Frobenius norm.
This avoids reconstructing a complete five- or six-dimensional fourth
tensor for every high harmonic.

The anchored constructor selects all 20 cubic directions from the 35
directions already evaluated by each P2468 fourth-order cell.  Therefore no
new low-direction multiplier solve is needed.  The new aggregate evaluator

```text
evaluate_chapter6_arb_correlated_one_high_tensor
```

takes those 20 common-path block families, applies the correlated Arb kernel
to each, and returns the complete one-high cubic tensor and its Frobenius
norm.  A synthetic rank-one common response closes all 20 directions in one
call.

There is one required embedding factor when this cubic norm is compared with
the full fourth-tensor budget.  If `h` is the fixed normalized high direction,
the reconstructed norm is

```text
sum_(i,j,k in low) T(h,i,j,k)^2.
```

The symmetric fourth tensor contains the same coefficient in all four
positions of `h`.  Therefore the complete exactly-one-high sector has

```text
||T_one-high||_F^2
    = 4 sum_(i,j,k in low) T(h,i,j,k)^2,

||T_one-high||_F
    = 2 ||T(h,.,.,.)||_F.                            (5)
```

`embedded_fourth_frobenius_upper` now applies the outward-rounded factor two.
The P10 budget checker uses this embedded norm, not the smaller fixed-slot
cubic norm.  This correction changes only the final norm accounting; it does
not change any Arb jet, resolvent identity, or reconstructed component.

The first authoritative source-adjacent P10 run exposed a python-flint 0.9
edge case: `abs(component)` returns `nan` when an Arb component interval
crosses zero.  The cubic Frobenius calculation now follows the existing
fourth-tensor convention and squares

```text
arb(abs(component).upper())
```

instead.  A dedicated crossing-zero regression test closes.  The corrected
authoritative run reports

```text
P10 embedded fourth Frobenius upper = 8.71032855313857
maximum directional response upper  = 0.786272937897593
mixed fourth target                  = 2701.73608171408
finite-projection margin factor      = 310.176139192886
elapsed time                         = 122.60 s.
```

This is the finite P10 response on the source-adjacent P2468 box.  It is not
the complete P2468 ball and does not contain the angular projection exterior.

The same source-adjacent checker has now been parameterized for P12.  The
authoritative 128-bit Arb run reports

```text
P12 embedded fourth Frobenius upper = 3.13318174834171
maximum directional response upper  = 0.278529575385619
mixed fourth target                  = 2701.73608171408
finite-projection margin factor      = 862.297912702966
elapsed time                         = 122.84 s.
```

This P12 number has exactly the same scope as the P10 number: a finite angular
projection on one source-adjacent P2468 box.  It does not promote the result to
the complete P2468 ball or a continuum source statement.

The P14 replay closes as well:

```text
P14 embedded fourth Frobenius upper = 1.23390303268436
maximum directional response upper  = 0.107855434413068
mixed fourth target                  = 2701.73608171408
finite-projection margin factor      = 2189.58541323661
elapsed time                         = 123.55 s.
```

P10, P12, and P14 therefore form three independently enclosed finite
high-harmonic data points.  Their decrease is evidence for diffusion damping,
but no monotonicity or summability claim for P16 and higher is inferred from
these three values.

The P2468 box cell now exports the same 20 complete Arb coefficient-block
families while evaluating its existing 35 directional jets.  The wrapper

```text
evaluate_chapter6_arb_p2468_correlated_high_cell
```

accepts any supplied finite-modal high-direction matrix and returns its
correlated one-high tensor over that checked base cell.

The authoritative source-adjacent P2468 box replay closes with the new common
paths included in `cell.closed`:

```text
spectral gap lower          = 0.199941992450403
total Frobenius upper       = 938.260014777560
mixed P8 Frobenius upper    = 679.235548235017
mixed fourth target         = 2701.73608171408
correlated common paths     = enclosed.
```

The replay shared a two-core host with two depth-5 workers and took
`957.06 s`; no additional matrix exponential is evaluated merely to export
the common paths.

## Verification

```bash
PYTHONPATH=src:. python3 -m pytest -q \
  tests/test_chapter6_wlc_correlated_response.py \
  tests/test_chapter6_wlc_arb_correlated_response.py \
  tests/test_chapter6_wlc_arb_symmetric_cubic.py
```

The non-Arb tests compare (2) with a direct finite difference and verify (4)
coefficient by coefficient.  The remote `python-flint` suite reports
`11 passed`, including the exact commuting Arb enclosure, cubic
reconstruction, and full 20-direction correlated tensor assembly.

## Claim boundary

Established:

- the exact all-length one-high resolvent identity;
- the exact third-order fixed-mass envelope identity;
- zero dependence on high-direction multiplier derivatives.
- an Arb block-Toeplitz enclosure of the correlated one-high response.
- the factor-two Frobenius embedding (5) from a fixed high slot into the
  complete symmetric fourth-tensor one-high sector.
- an exact minimal 20-direction Arb frame for the one-high trilinear tensor.
- an Arb assembler for all 20 correlated directional jets and their tensor.
- a checked P2468-cell export and high-direction wrapper for those paths.

Not established:

```text
fixed_mass_tensor_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

Wiring the Arb kernel to the P2468 base-cell coefficient blocks and
reconstructing the one-high trilinear tensor are the next implementation
gates.
