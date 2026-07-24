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

## Computational consequence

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

Promote the common field and multiplier path to the existing block-Toeplitz
Taylor algebra through order three.  Applying (2) coefficientwise then gives
the complete correlated `D_h D_f^3 F` response over one base cell.  This is
the required interface for a P10/P12 base-cell enclosure and later
diffusion-localized P14-and-higher control.

## Verification

```bash
PYTHONPATH=src:. python3 -m pytest -q \
  tests/test_chapter6_wlc_correlated_response.py
```

The tests compare (2) with a direct finite difference and verify (4)
coefficient by coefficient.

## Claim boundary

Established:

- the exact all-length one-high resolvent identity;
- the exact third-order fixed-mass envelope identity;
- zero dependence on high-direction multiplier derivatives.

Not established:

```text
fixed_mass_tensor_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

The Arb block-Toeplitz enclosure of (2) over the P2468 base cells is the next
implementation gate.
