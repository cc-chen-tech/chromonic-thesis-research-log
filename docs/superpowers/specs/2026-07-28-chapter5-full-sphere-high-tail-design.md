# Chapter 5 full-sphere high-response tail design

## Scope

This package addresses one remaining Gate 6 statement at the baseline

```text
beta=1, J=0, d=1, U=0, l_p=10.
```

The input is the continuum stationary-source rectangle certified by S24 and
the exact-source retained response certified by S28. The output is a
degree-14-and-above response-tail bound for every full-sphere real harmonic.

The package does not identify or quotient the continuum rotational Goldstone
directions. It does not claim continuum coercivity by itself.

## Mathematical reduction

Let `B` be the fixed-mass response in interaction-energy coordinates. It is a
positive covariance Schur complement:

```text
0 <= B <= B_grand.
```

Split the full-sphere harmonic space at degree 12. S28 gives, for every
nonrotational signed-order retained block,

```text
||B_LL|| <= 1-gamma,
gamma >= 0.377207476411.
```

For real harmonics normalized in `dOmega/(4 pi)`, the addition theorem gives

```text
|Y_lm(u)| <= sqrt(2l+1).
```

Therefore multiplication by

```text
Y_lm/sqrt(2l+1)
```

has `L2` operator norm at most one, and every orthogonal block of that
multiplication operator has norm at most one. This holds for every real
signed order, not only for the axisymmetric Legendre mode.

S24 supplies a finite Metzler block comparison in the axisymmetric
representation. Insert the dimension-free unit block-norm matrix twice into
this comparison semigroup and sum all aggregate lengths with Arb. This first
tests whether direct reuse can meet the required target. Promoting the result
to a scalar `C_fs` uniform in `l,m` additionally requires an enclosed
signed-order generator comparison; that premise must be recorded separately
and fail closed until proved.

If that additional premise closes, the scalar constant must satisfy

```text
<e_lm, B e_lm> <= C_fs W_l (2l+1),
```

after the shell degeneracy is restored. Equivalently, summing all high
diagonal entries gives

```text
trace(B_HH)
 <= C_fs sum_(even l>=14) (2l+1) 2 rho [-kappa_l]
 = delta_tail.
```

The Onsager shell sum is enclosed by the existing exact recurrence plus its
analytic remainder.

Because `B` is positive, write `B=XX*` and split `X=(X_L,X_H)`. Then

```text
||B|| = ||X_L*X_L + X_H*X_H||
     <= ||B_LL|| + ||B_HH||
     <= 1-gamma+delta_tail.
```

Thus every nonrotational continuum block has

```text
I-B >= (gamma-delta_tail) I.
```

The numerical gate closes only if `delta_tail<gamma`.

## Alternatives considered

### Extend the exact Galerkin atlas

One could build exact Gaunt and response atlases at cutoffs 16, 20, or 24,
then bound only the more remote tail. This is direct but creates millions of
retained coefficients and thousands of Arb directional jets. It is not the
first implementation.

### Prove a global Sobolev response inequality

An inequality

```text
S <= C_WLC (-Delta)^(-1)
```

would give an `O(l^-5)` tail. It is mathematically attractive, but proving
the ordered-source constant requires an additional heat-semigroup or
ground-state-transform theorem. It remains a fallback if the block
comparison constant is too large.

### Recommended: positive trace plus block comparison

This route uses the already certified source rectangle and has an explicit
fail-closed scalar target. It is the implementation selected here as a route
audit. The axisymmetric S24 generator comparison is not silently promoted to
all signed orders.

## Components

### Dimension-free full-sphere insertion envelope

Generalize the existing normalized high-direction operator envelope from the
Legendre wording to all real spherical harmonics. Record the addition-theorem
premise explicitly and test that no dimension or signed-order factor is
omitted.

### Arb grand-response comparison

Add a small comparison-kernel function that accepts:

- the certified symmetric Metzler base comparison matrix;
- one nonnegative block-norm insertion matrix;
- activity and molecular density;
- the protected endpoint block;
- Arb precision.

It evaluates the two ordered insertion paths, sums every aggregate length,
and returns a uniform normalized grand-response upper bound. It does not
apply a fixed-mass Schur complement; instead it records the exact inequality
`B_fixed <= B_grand`.

### Full-sphere tail certificate

Add a pure directed-arithmetic certificate containing:

- retained separation lower bound;
- uniform normalized response upper bound;
- exact Onsager shell-tail upper bound;
- molecular density and first high degree;
- complete high trace upper bound;
- nonrotational continuum separation lower bound;
- source/comparison/positivity enclosure flags;
- explicit false flags for Goldstone quotient and continuum coercivity.

### Production checker

The checker must:

1. reconstruct S24 from its authoritative source and verify its source
   signature and `continuum_source_enclosed` marker;
2. reconstruct the same three-shell base comparison from parsed S24
   evidence, not from hard-coded production constants, while recording its
   full-sphere signed-order extension as a separate open premise;
3. evaluate the Arb grand-response comparison;
4. evaluate the exact shell tail from degree 14 to infinity;
5. apply the pure certificate;
6. print `continuum_high_tail_enclosed=true` only if every preceding gate and
   `delta_tail<gamma` close;
7. print `continuum_goldstone_quotient=false` and
   `continuum_coercivity=false`.

Missing blocks, source-marker contradictions, a nondecaying comparison
matrix, an open Arb response, an inflated trace/lower bound, or any continuum
claim promotion must return nonzero.

## Testing

Tests are written before implementation.

- addition-theorem envelope in several dimensions and invalid controls;
- scalar and two-block synthetic comparison systems against direct finite
  aggregate sums;
- outward trace arithmetic and the exact condition
  `delta_tail<gamma`;
- adversarial checker inputs with missing/duplicated evidence, inflated
  lower bounds, open source/comparison flags, and Goldstone/coercivity
  promotion;
- authoritative production checker under `PYTHONWARNINGS=error`;
- S24, S27, S28 prerequisite checkers;
- deterministic Chapter 5 paper builder;
- complete pytest suite before publication.

## Acceptance and claim boundary

There are two acceptable scientific outcomes.

1. `delta_tail<0.377207476411` and the full-sphere generator comparison
   premise closes: certify the complete degree-14-and-above response tail and
   positive nonrotational continuum separation.
2. `delta_tail>=0.377207476411`: publish a reproducible no-go for this
   comparison architecture and leave the high-tail gate open.

Neither outcome is a continuum Goldstone-quotient theorem, a final continuum
coercivity theorem, a finite-wavevector result, or an exclusion of
disconnected competing phases.
