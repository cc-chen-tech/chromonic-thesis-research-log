# Chapter 6 Arb fixed-mass P2 multiplier jet

## Purpose

The Chapter 6 outward proof needs directional response derivatives at fixed
molecular mass, not at fixed multiplier.  This package encloses the scalar
multiplier jet through order four along the authoritative interaction-whitened
P2 direction for the L60 WLC source.  It includes every aggregate length by
summing `n<=200` with Arb and bounding `n>200` analytically.

It does not yet enclose the fourth P2 response, the complete finite low tensor,
or any angular direction outside P2.

## Fixed-mass identity

Write

```text
B(t) = B0 - sqrt(w2) G2 t - lambda(t) I,
lambda(t) = lambda0 + lambda1 t + ... + lambda4 t^4,
Q_n(t) = e0^T exp[n B(t)] e0,
M(t) = z sum_(n>=1) n Q_n(t).
```

The constraint is `M(t)=rho`.  Its multiplier slope is

```text
-dM/dlambda = chi = z sum_(n>=1) n^2 Q_n > 0.
```

At Taylor order `k`, evaluate the known mass coefficient with `lambda_k=0`.
Because the unknown coefficient enters as `-chi lambda_k`, the recursive
solution is

```text
lambda_k = known_mass_coefficient / chi.
```

For the nonlinear order-zero equation, zero containment of `M-rho` is not an
existence proof.  The implementation instead starts from an interval `X`
around the source multiplier and evaluates the susceptibility over all of
`X`.  With center `x0`, it constructs the interval Newton image

```text
N(X) = x0 + (M(x0)-rho) / chi(X).
```

The gate requires `N(X)` to lie strictly inside `X`.  The unique order-zero
mass root is then enclosed by `N(X)`, which becomes the multiplier ball used by
the higher-order recursion.

At the authoritative point,

```text
X    = [1.8949782221625711, 1.8949782223625717]
N(X) = [1.8949782222626215, 1.8949782222626232].
```

The code substitutes each resulting Arb ball back into the generator jet and
requires the corresponding mass residual interval to contain zero.

## Finite length recurrence

One unit-length block-Toeplitz exponential gives coefficient matrices `E_k`.
For aggregate length `n`, coefficient powers obey

```text
P_k^(n+1) = sum_(j=0)^k P_j^(n) E_(k-j).
```

This computes all lengths through 200 with one 155 by 155 Arb exponential,
rather than one exponential per length.  The finite mass coefficients are

```text
M_k^N = z sum_(n=1)^N n P_k^(n)[0,0].
```

## Infinite length tail

The live L60 continuum occupation check gives

```text
certified spectral gap = 0.22471483679211543.
```

The tail routine applies `nextafter(gap,-infinity)`, so the actual lower bound
used is

```text
used spectral gap = 0.22471483679211537.
```

The source builder evaluates its Galerkin spectrum with `numpy.linalg.eigh`,
whose default convention uses the lower triangle as the Hermitian matrix.  The
Arb path reproduces that convention by mirroring the lower triangle of both the
WLC generator and P2 Gaunt matrix.  It rejects an input if the discarded upper
triangle differs by more than `1e-12` relative scale.  The live source defect
is only `1.1102230246251565e-16` for each matrix.

The projected generator is therefore self-adjoint, and the Barta spectral
bound gives

```text
Q_n = <e0, exp(nB0)e0> <= ||exp(nB0)|| <= exp(-gamma n).
```

No heat-trace prefactor is needed in this particular `L2` operator-norm bound.
The larger continuum `decay_prefactor` belongs to the separate smoothing and
occupation estimate; using it here would be valid but unnecessarily weak.

For generator-coefficient row-sum bounds `b1,...,b4`, the scalar exponential
majorants through fourth order are

```text
c0 = 1
c1 = n b1
c2 = n b2 + n^2 b1^2/2
c3 = n b3 + n^2 b1 b2 + n^3 b1^3/6
c4 = n b4 + n^2(b1 b3 + b2^2/2)
     + n^3 b1^2 b2/2 + n^4 b1^4/24.
```

The extra molecular-mass factor `n` requires exact geometric moments through
order five.  At the final substituted jet, the `n>200` upper charges are

```text
order 0 = 1.82631354265e-17
order 1 = 8.74853555199e-15
order 2 = 2.09669587935e-12
order 3 = 3.35215036147e-10
order 4 = 4.02218243386e-08.
```

## Authoritative result

At 128-bit Arb precision, `L=60` and `N=200`, the coefficient balls have
midpoint and radius

```text
lambda0 =  1.8949782222626224  +/- 7.92634957789e-16
lambda1 = -1.3945950181675328  +/- 3.74661580993e-14
lambda2 =  0.07432328002235666 +/- 1.98885124949e-13
lambda3 =  0.03440027232553471 +/- 1.65346120584e-11
lambda4 =  0.01989201820172983 +/- 1.94507761286e-09.
```

The all-length susceptibility interval is

```text
[21.136612543603619, 21.136612543604176],
```

which is strictly positive.  The substituted residual intervals are

```text
order 1 = [-8.68912172152e-13,  8.63689238958e-13]
order 2 = [-8.38921849073e-12,  8.38949691635e-12]
order 3 = [-6.99558900775e-10,  6.99559033580e-10]
order 4 = [-8.22951828850e-08,  8.22951833401e-08].
```

Every interval contains zero.  Therefore the scalar fixed-mass multiplier jet
along this P2 path is enclosed for all aggregate lengths.

## Claim boundary

Established:

```text
p2_fixed_mass_multiplier_jet_enclosed=1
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

The first false flag is intentional: although the all-length mass constraint is
enclosed, the finite-length fourth response has not yet been evaluated with
the multiplier jet.  This package cannot be used to claim the P2 response or
the full Chapter 6 theorem.

## Next step

Use the enclosed `lambda0,...,lambda4` balls in the P2 transfer jet, extract the
fourth directional response, multiply by the polarization and energy-radius
factors, and compare its interval upper bound with the remaining outward
tensor-variation allowance `28.3361150295`.  Only that comparison can promote
the source-specific P2 response flag.
