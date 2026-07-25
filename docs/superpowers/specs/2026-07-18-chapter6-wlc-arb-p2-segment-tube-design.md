# Chapter 6 WLC Arb P2 Segment Tube Design

## Objective

Upgrade the enclosed P2 fourth derivative at the source center to a validated
supremum on the complete interaction-energy segment

```text
|t| <= r_E = 0.012319963762320947.
```

The checker must derive `r_E` from the live source interaction embedding and
round it downward until the outward product satisfies
`embedding * r_E <= r_h`.

The result must prove a parameterized fixed-mass root for every `t`, not infer
one from sampled midpoint solves.

## Parametric interval Newton gate

For a coordinate cell `T=[t_-,t_+]`, let `X` be a multiplier interval and let
`lambda_p` be a point predictor.  Define

```text
F(t,lambda) = z sum_(n>=1) n Q_n(t,lambda) - rho,
-partial_lambda F = chi(t,lambda) > 0.
```

Using Arb finite sums through `N=200` and the analytic infinite-length tail,
compute

```text
N(T,X) = lambda_p + F(T,lambda_p) / chi(T,X).
```

The cell closes only if `N(T,X)` lies strictly inside `X`.  Standard
parameterized interval Newton theory then gives one fixed-mass root
`lambda(t)` for every `t in T` and encloses the entire graph by `N(T,X)`.

## Derivative tube

Treat `T` and `N(T,X)` as the order-zero generator balls.  Introduce an
auxiliary local coordinate `s` and recursively solve the Taylor coefficients
of `lambda(t+s)` through order four.  Interval arithmetic over `T` encloses the
implicit derivatives for every base point in the cell.  Every substituted
mass coefficient must contain zero and the susceptibility lower endpoint must
remain positive.

## Fourth response

For each cell, enclose

```text
D4(T) = 4! [A_4(T) + rho lambda_4(T)] / rho,
A_4(T) = z sum_(n>=1) [s^4] Q_n(t+s).
```

The finite recurrence accumulates `n<=200`; explicit geometric moment bounds
cover `n>200`.  The cell charge is

```text
(4^4/4!) sup(abs(D4(T))) r_E.
```

The tube charge uses the maximum over all cells and must be smaller than
`28.3361150295`.

Every Arb-to-binary64 upper bound and every positive certificate product must
be rounded outward.  The remaining allowance must be rounded downward.

## Spectral envelope

Use the already certified whole-ball shifted gap

```text
sigma = 0.22471483679211543 - 2(0.025)
      = 0.17471483679211543.
```

This gap applies to every P2 cell and its fixed-mass tube.  It must be supplied
as a whole-domain lower bound; no midpoint eigenvalue may replace it.

The source-specific checker must verify both contributions on the complete
domain used by interval Newton:

```text
||-sqrt(w_2) G_2||_Arb <= total interaction embedding,
||-sqrt(w_2) G_2||_Arb * sup_T |t| <= r_h,
sup_X |lambda-lambda_source| < r_h,
combined generator displacement <= 2 r_h.
```

Checking only the Newton image is insufficient because the susceptibility and
tail denominator are evaluated on the larger multiplier domain `X`.

## Claim boundary

Closing every cell may promote a dedicated
`source_specific_p2_segment_certified` flag.  It does not certify P4/P6,
arbitrary retained directions, the high-angular tail, or the final continuum
theorem.  Those flags remain false until separate transfer bounds are proved.
Smoke mode records only the generic segment result and must not promote the
source-specific flag without evaluating the live source.
