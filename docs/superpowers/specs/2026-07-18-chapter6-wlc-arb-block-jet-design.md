# Chapter 6 WLC Arb Block-Jet Design

## Objective

Replace finite differences and binary64 arithmetic in the finite `n<=200`
outward-response problem by reproducible Arb ball arithmetic.  The first
package validates the matrix-exponential jet representation and measures
interval growth.  It does not promote any Chapter 6 theorem claim.

The subsequent physics package will combine the validated jet engine with a
fixed-mass multiplier jet and a separate high-angular-mode tail.  Only that
combined package can attempt to fit inside the remaining tensor-variation
allowance

```text
28.3361150295.
```

## Rejected approaches

### Enumerate the full fourth-order tensor

The `L60` axisymmetric field has 30 nonconstant directions.  A direct fourth
tensor has `30^4=810000` entries before interval subdivision.  Repeated Arb
matrix exponentials for every entry and every `n<=200` are not a defensible
first implementation.

### Use only global semigroup norms

The existing global implicit-multiplier derivative estimate is dominated by
the crude `lambda'''` bound and gives an outward fourth-derivative scale near
`10^11`.  It cannot use the observed low-rank/low-mode structure and does not
close the available budget.

### Selected: directional block jets plus analytic angular tails

Use one scalar path at a time.  Arb encloses all coefficients of the matrix
exponential along a low-dimensional interval direction box.  Real
polarization converts diagonal directional control to a symmetric multilinear
bound.  Directions and base-field components outside the retained box are
charged to an independent Sobolev/angular tail.

This architecture avoids tensor enumeration and keeps the finite arithmetic
and continuum tail as separate auditable claims.

## Block-Toeplitz jet identity

Let

```text
B(t) = B_0 + B_1 t + ... + B_p t^p,  p<=4.
```

Construct the upper block-Toeplitz matrix

```text
T(B)_(i,j) = B_(j-i),  0<=i<=j<=p,
T(B)_(i,j) = 0,        i>j.                         (1)
```

Then the `(0,k)` block of

```text
exp[n T(B)]
```

is the coefficient of `t^k` in `exp[n B(t)]`.  In the affine case
`B(t)=B_0+tB_1`,

```text
k! [exp(nT)]_(0,k)
 = D^k exp(nB_0)[nB_1,...,nB_1].                   (2)
```

The prototype must verify (1)-(2) for:

- a scalar commuting generator, where every derivative is analytic;
- a noncommuting `2x2` generator, against a high-precision central stencil for
  orders one and two;
- zero higher coefficients and a nonzero quadratic coefficient `B_2`.

## Arb source enclosure

The repository source state is currently binary64.  Every float passed to Arb
must be enclosed rather than treated as an exact decimal measurement.  Convert
`x` to an Arb ball centered at the exact decimal rendering of `x` with radius
at least one binary64 ulp:

```text
[x-ulp(x), x+ulp(x)].                               (3)
```

The constructor must reject nonfinite values.  Matrix dimensions, jet order,
and coefficient shapes are exact integers and require no interval.

The rigorous backend is optional because `python-flint` does not support every
Python version allowed by the base package.  Add

```text
[project.optional-dependencies]
rigorous = ["python-flint>=0.8.0; python_version >= '3.10'"]
```

and import `flint` lazily.  Base tests remain runnable on Python 3.9.  Arb tests
skip only when the optional backend is absent; the authoritative rigorous
checker must fail, not skip, when Arb is unavailable.

## Fixed-mass physics layer

For a whitened direction `v`, write

```text
h(t) = h_* + A^(1/2) x + t A^(1/2) v,
lambda(t) = lambda_0 + lambda_1 t + ... + lambda_4 t^4.
```

The generator jet is

```text
B_0 = Delta/(2l_p) - h_* - A^(1/2)x - lambda_0 I,
B_1 = -A^(1/2)v - lambda_1 I,
B_k = -lambda_k I,  k=2,3,4.                       (4)
```

For each coefficient order, impose that the corresponding coefficient of the
molecular-mass series is zero.  The new `lambda_k` enters linearly through the
mass susceptibility.  Solve recursively with interval division only after the
susceptibility ball is proved not to contain zero.

The fixed-mass solver must expose the interval residual coefficient at each
order and reject any step whose residual does not contain zero.

## Direction and base-field boxes

Start with retained directions `P2,P4,P6`.  The Euclidean unit sphere is
contained in the coordinate box `v_i in [-1,1]`; the energy ball is contained
in `x_i in [-R_E,R_E]`.  This box loses correlations but is safe.

Run feasibility refinements over retained dimensions

```text
K = 1, 2, 3, 4, 6.
```

For each `K`, report interval midpoint, radius, and width of the fourth
directional derivative after summing `n=1,...,200`.  If widths grow
superlinearly or become nonfinite, split the direction box before increasing
`K`.  Do not silently replace a failed interval computation by midpoint
arithmetic.

## Length sum and activity

Every finite length uses the same activity prefactor

```text
z = 0.7408182206817179,
```

not the semigroup decay prefactor.  For each `n`, construct `exp[nT(B)]`,
extract the required partition/mass coefficients, and sum Arb balls through
`n=200`.  The already closed analytic package separately charges all `n>200`.

## Polarization and budget

The directional fourth derivative is converted with the conservative real
polarization constant

```text
P4 = 4^4/4! = 32/3.
```

Any fourth-derivative norm is multiplied by the energy radius before being
charged as variation of the third-derivative tensor.  The final finite package
must include:

```text
finite n<=200 interval charge
retained-direction box/subdivision charge
high-angular base and direction tails
Arb input and arithmetic radii.
```

Their sum must be strictly below `28.3361150295` with a positive outward
margin.

## Software decomposition

Create `src/chromonic/chapter6_wlc_arb_block_jet.py` for:

- lazy Arb backend loading;
- binary64-to-Arb enclosure;
- block-Toeplitz assembly;
- matrix-exponential coefficient extraction;
- scalar and matrix jet diagnostics.

Create `scripts/check_chapter6_wlc_arb_block_jet.py` for smoke/full backend
checks and interval-width reporting.  Create
`tests/test_chapter6_wlc_arb_block_jet.py` with backend-independent validation
and optional Arb tests.

The fixed-mass physical solver belongs in a later focused module after the jet
prototype establishes acceptable interval behavior.

## Claim boundary

The prototype may set only

```text
arb_backend_available=1
binary64_inputs_enclosed=1
block_jet_identity_enclosed=1
```

when its gates pass.  It must retain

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

The prototype is a validated arithmetic primitive, not the outward-response
theorem.
