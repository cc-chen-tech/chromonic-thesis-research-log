# Chapter 6 WLC Arb Fixed-Mass P2 Jet Design

## Objective

Construct a validated fixed-molecular-mass WLC generator jet through order four
along the whitened `P2` interaction direction at the authoritative `L60`
nematic source.  This is the first physical use of the Arb block-exponential
primitive.

The package must preserve Arb balls for every recursively solved multiplier
coefficient.  The current midpoint prototype is evidence for feasibility, not
an interval certificate.

## Authoritative path

Let `G_l` denote the even-Legendre Gaunt multiplication matrix and let

```text
a_2 = -2 d M kappa_2 + u M/5
    = 0.5970996790771342,

sqrt(a_2) = 0.7727222522207667.
```

In the interaction-energy coordinate `x`, use

```text
h(x) = h_* + sqrt(a_2) x e_2,

lambda(x) = lambda_0 + lambda_1 x + ... + lambda_4 x^4,

B_0 = Delta/(2l_p) - h_* - lambda_0 I,
B_1 = -sqrt(a_2) G_2 - lambda_1 I,
B_k = -lambda_k I,  k=2,3,4.                    (1)
```

The coefficients `lambda_k` are Taylor coefficients.  The physical
derivatives are `k! lambda_k`.

## Arb-preserving block interface

The existing block-jet primitive accepts binary64 matrices and encloses each
entry.  Add a second interface that accepts already enclosed `arb_mat`
coefficient blocks and an Arb contour length.  It must:

- validate square, equal-sized blocks and orders through four;
- copy input balls without replacing them by midpoints;
- construct the same upper block-Toeplitz matrix;
- return exponential coefficient blocks and maximum input/output radii;
- preserve all false physics-claim flags.

This interface is required because each `lambda_k` is an interval quotient,
not a point value.

## Unit-step jet and finite length recurrence

Compute the unit-step coefficient blocks

```text
E_k = [x^k] exp(B(x)),  k=0,...,p.                (2)
```

Do not exponentiate a `(p+1)31` matrix separately for every chain length.
Instead propagate

```text
P_0^(0)=I,  P_k^(0)=0 for k>0,

P_k^(n+1) = sum_(j=0)^k P_j^(n) E_(k-j).          (3)
```

Then

```text
P_k^(n) = [x^k] exp(nB(x)).                       (4)
```

Equation (3) requires at most 15 products of `31x31` Arb matrices per length
at order four and avoids powers of a full `155x155` block matrix.

## Molecular mass coefficients

Let

```text
Q_(n,k) = e_0^T P_k^(n) e_0,
z = exp(-0.3) = 0.7408182206817179.
```

The finite molecular-mass Taylor coefficients are

```text
M_k^N = z sum_(n=1)^N n Q_(n,k),  N=200.          (5)
```

The positive mass susceptibility at the base point is

```text
chi^N = z sum_(n=1)^N n^2 Q_(n,0).                (6)
```

The authoritative midpoint scale is

```text
chi^200 = 21.1366125436.
```

The relative-mass Jacobian used elsewhere is `-chi/M`, explaining the
apparently different value `-7.69728084150`.

## Recursive multiplier solution

Suppose `lambda_1,...,lambda_(k-1)` are enclosed.  Set `lambda_k=0` and compute
the known order-`k` mass coefficient `R_k`.  Since `-lambda_k I` commutes with
the base generator, its order-`k` contribution is exactly

```text
-chi lambda_k.
```

Therefore solve

```text
lambda_k = R_k / chi.                              (7)
```

The division is valid only if the Arb susceptibility ball is strictly
positive.  Rebuild the order-`k` jet with the quotient ball and require the
mass coefficient to contain zero.

Midpoint feasibility values are

```text
lambda_1 = -1.39459501816755
lambda_2 =  0.0743232800223493
lambda_3 =  0.0344002723255296
lambda_4 =  0.0198920182017263.
```

After midpoint substitution, the finite mass coefficient midpoints are below
`4e-15`; their Arb radii grow from approximately `8e-14` to `5e-13`.

## Infinite length remainder

The multiplier recursion is an all-length constraint.  Finite summation alone
cannot certify it, even when `N=200` is numerically ample.

Use the certified shifted spectral gap `tau>0` and `q=exp(-tau)`.  For the base
partition,

```text
0 <= Q_(n,0) <= q^n.                               (8)
```

Hence

```text
0 <= M_0^tail <= z sum_(n>N) n q^n,
0 <= chi^tail <= z sum_(n>N) n^2 q^n.              (9)
```

For derivative order `k`, define the scalar majorant

```text
g(t) = sum_(j=1)^k ||B_j|| t^j,
c_(n,k) = [t^k] exp[n g(t)].                       (10)
```

The Duhamel expansion gives

```text
|Q_(n,k)| <= q^n c_(n,k).                          (11)
```

Because `k<=4`, `c_(n,k)` is an explicit polynomial in `n` of degree at most
four.  Sum (11) exactly with the geometric moment formulas already used by the
outward length-tail package.  Add the symmetric interval
`[-T_k,T_k]` to every known coefficient `R_k` before applying (7).

For an interval symmetric matrix, bound `||B_j||_2` by its maximum absolute
row sum using outward Arb endpoints.  No midpoint eigenvalue may be used for
the derivative-tail certificate.

## Base mass gate

At `k=0`, require

```text
M_target in M_0^200 + [0,M_0^tail].                (12)
```

The current midpoint finite sum is

```text
M_0^200 = 2.74598432546937 +/- 2.7e-14,
M_target = 2.745984325468291.
```

The approximately `1.1e-12` discrepancy is dominated by the binary64 source
root residual and reconstruction arithmetic, not by a physically relevant
chain population beyond 200.  If (12) does not contain the target, enlarge the
`lambda_0` input ball by a validated interval-Newton correction.  Do not hide
the discrepancy inside an arbitrary tolerance.

## Outputs and claim boundary

Create a focused fixed-mass result containing:

- every `lambda_k` ball and `k! lambda_k` derivative ball;
- finite and tail mass coefficients by order;
- the susceptibility ball and proof that it excludes zero;
- substituted residual balls and zero-containment gates;
- timing and maximum Arb radius diagnostics.

The package may set

```text
p2_fixed_mass_multiplier_jet_enclosed=1
```

only when the base mass and every order-one-through-four residual gate closes.
It must retain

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

The next package will use the enclosed multiplier jet to evaluate the P2
fourth directional response and compare its polarization/radius charge with
the remaining `28.3361150295` budget.
