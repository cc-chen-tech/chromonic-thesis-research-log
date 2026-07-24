# Chapter 6 WLC: uniform reduced-multiplier transport gate

## Question

The source fixed-mass reduction uses the cancellation

```text
mu = lambda - kappa
```

and only requires `D mu`, `D2 mu`, and `D3 mu`.  The P2468 Arb cells now
enclose the full multiplier tensors through fourth order.  The remaining
question is whether those cellwise bounds transport the small source
derivatives across the complete physical ball without exhausting the
one-high fourth-response budget.

## Transport identity

For energy radius `r`, the radial fundamental theorem of calculus gives

```text
M_k(r) <= M_k(0) + r (L_(k+1) + K_(k+1)),  k = 1,2,3,
```

where `M_k` bounds `D^k mu`, `L_(k+1)` bounds the multiplier derivative,
and `K_(k+1)` bounds the principal eigenvalue derivative.  The zeroth entry
exported by each Arb cell is the affine first-order remainder, so the global
transport uses entries one through three, namely `L2,L3,L4`.

## Current v2 prefix diagnostic

The first six enriched remote cells give the provisional global maxima

```text
L2 <=    0.876814482435
L3 <=   16.6203992819
L4 <= 2165.32397751.
```

With

```text
r = 0.0123199637623
M(0) = (0.0652786782597, 0.0688407310114, 0.128932984861)
K = (6.01568178437, 53.5008135998, 793.020962665),
```

the transported reduced-multiplier bounds are

```text
M(r) = (0.150193982499, 0.932731532683, 36.5756354443).
```

Substitution into the exact one-high fixed-mass product rule gives

```text
principal plus projector subtotal = 2630.66995855
mixed fourth-response target      = 2701.73608171
remaining transverse allowance    =   71.0661231653.
```

Thus the provisional v2 prefix still has a positive uniform transport
budget.  This is substantially tighter than the source allowance and makes
the eventual full-cover maximum decisive.

## Checker gate

The P2468 ball checker now:

1. takes cellwise maxima of the four exported multiplier quantities;
2. transports the source `D^1..D^3 mu` bounds using the enclosed
   `D^2..D^4 lambda` tensors;
3. evaluates the exact fixed-mass nondecaying response;
4. rejects the certificate with `failed:transport` if the remaining
   transverse allowance is nonpositive.

The new output fields are

```text
transported_reduced_multiplier_derivative_bounds
uniform_nondecaying_fourth_subtotal
uniform_remaining_transverse_allowance
uniform_reduced_multiplier_transport_enclosed
```

## Claim boundary

This closes only the reduced-multiplier transport implication once every
retained P2468 cell has an enriched Arb record and the global budget remains
positive.  It does not certify the transverse semigroup response, a
continuous angular source, or continuum coercivity.  The current six-cell
numbers are a resumable-prefix diagnostic, not yet a complete ball theorem.
