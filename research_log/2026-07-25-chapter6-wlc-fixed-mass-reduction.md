# Chapter 6 one-high fixed-mass reduction

## Exact reduction

Let `G(x)` be the self-adjoint transfer generator, `kappa(x)` its simple
principal eigenvalue, and `lambda(x)` the multiplier selected by the annealed
fixed-mass constraint.  In principal gauge,

```text
C(x)  = G(x) - kappa(x) I,
mu(x) = lambda(x) - kappa(x),
exp[n(G-lambda I)] = exp(-n mu) exp(n C).
```

For the normalized endpoint

```text
A_n(x) = <e0, exp[n C(x)] e0>,
```

the fixed-mass free energy satisfies the envelope identity

```text
D_h F / rho
  = D_h kappa - (z/rho) sum_(n>=1) exp(-n mu) D_h A_n.       (1)
```

Differentiate (1) three times in one common direction `f`.  Writing
`A_h^(j)=D_h D_f^j A_n`, the complete shape term is

```text
D_f^3 [exp(-n mu) A_h] = exp(-n mu) [
    A_h^(3)
  - 3 n mu_f A_h^(2)
  + (3 n^2 mu_f^2 - 3 n mu_ff) A_h^(1)
  + (-n mu_fff + 3 n^2 mu_f mu_ff - n^3 mu_f^3) A_h
].                                                            (2)
```

Equation (2) is the useful structural result.  A mixed fourth derivative with
one high insertion contains only the three pure-`f` reduced-multiplier
derivatives

```text
mu_f, mu_ff, mu_fff.
```

No high-direction multiplier derivative occurs.  This is the fixed-mass
envelope cancellation that the earlier generic multiplier majorant missed.

## Source P2468 reduced multiplier

The authoritative P2468 exact frame has 35 directions.  For each normalized
direction, the checker subtracts the principal-eigenvalue Taylor coefficients
from the all-length Arb multiplier Taylor coefficients, reconstructs the
homogeneous reduced-multiplier polynomial, and takes the symmetric derivative
tensor Frobenius norm.

The source diagnostic gives

```text
||D mu||_F   <= 0.0652786782597
||D2 mu||_F  <= 0.0688407310114
||D3 mu||_F  <= 0.128932984861
```

These are derivative-tensor norms.  If the order-`k` Taylor polynomial is
`sum_alpha c_alpha x^alpha`, the implemented identity is

```text
||D^k mu||_F^2
  = sum_(|alpha|=k) k! alpha! |c_alpha|^2.                    (3)
```

## Nondecaying budget

Split the normalized semigroup into

```text
exp(n C) = P + S_n.
```

Using the sharp aggregate P8-and-higher projector bounds

```text
(1.04942377408, 6.22207398784,
 55.3363745888, 656.182993778),
```

the principal fourth response `898.320411592`, the conservative reduced-gap
lower bound `0.174714836792`, and exact geometric moments, equation (2) gives

```text
projector shape response       = 1045.33396027
principal fourth response      =  898.320411592
nondecaying subtotal           = 1943.65437186
mixed fourth response target   = 2701.73608171
remaining transverse allowance = 758.081709853.
```

Thus the principal and endpoint-projector channels do not exhaust the mixed
response budget.  This replaces the earlier `1e10`--`1e16` generic estimates
with the exact fixed-mass cancellation and a positive, explicit remainder.

## Source-to-ball transport criterion

The source cancellation can be retained without recomputing `mu` from
separate large `lambda` and `kappa` bounds.  Along the radial segment from the
source to a point `x` with `||x||<=r`, the fundamental theorem of calculus
gives, for `k=1,2,3`,

```text
M_k(r) <= M_k(0) + r [L_(k+1) + K_(k+1)],             (4)
```

where `L_j` and `K_j` are uniform multilinear bounds for `D^j lambda` and
`D^j kappa`.  The source norms `M_k(0)` may be the stronger Frobenius bounds
reported above.  Equation (4) is implemented by
`chapter6_transport_reduced_multiplier_bounds`.

For orientation, the source multiplier derivative Frobenius diagnostics are

```text
||D lambda||_F  <= 1.43737779582
||D2 lambda||_F <= 0.255026545078
||D3 lambda||_F <= 0.301933525708
||D4 lambda||_F <= 0.623249411633.
```

These source numbers are not substituted as uniform ball bounds.  They show,
however, that the required box outputs are naturally small.  Using the sharp
gap and the general principal bounds

```text
K2 <=   6.01568178437
K3 <=  53.5008135998
K4 <= 793.020962665,
```

the deliberately loose acceptance envelope

```text
L2 <= 1,  L3 <= 1,  L4 <= 1000
```

would imply

```text
M1(r) <=  0.151711624
M2(r) <=  0.740288780
M3(r) <= 22.2188863
```

at `r=0.0123199637623`.  The resulting nondecaying subtotal is
`2460.61210241`, still below the target by `241.12397930`.  This is an
acceptance target, not a certified result: every retained P2468 box must now
export its actual `L2,L3,L4` bounds and pass (4).

## First authoritative box output

The P2468 box evaluator now reconstructs the complete multiplier Taylor tensor
from the same 35 directional jets already used for the fourth-response tensor.
For the source-adjacent authoritative box, the outward Frobenius bounds are

```text
order 1 affine remainder =   0.0257873509580
L2                       =   0.789165380017
L3                       =  11.1361167530
L4                       = 340.326529712.
```

The first number is the remainder after the declared affine multiplier slopes;
only `L2,L3,L4` enter (4).  Substitution into the transport criterion, using
the complete physical radius rather than the smaller distance to this box,
gives

```text
M1 <=  0.149114148733
M2 <=  0.865165370665
M3 <= 14.0917330211

nondecaying subtotal       = 2405.69476881
remaining target allowance = 296.041312907.
```

This is one box, not a ball maximum.  Its role is to verify that the new
multiplier output is finite, compatible with the exact response tensor, and
on a scale that can plausibly pass the global transport gate.

Checkpoint certificate `chapter6-p2468-cell-v2-prefix120-multiplier` now
records the four multiplier tensor bounds.  Legacy records without these
fields are deliberately excluded from the strengthened replay, so the old
tensor-only cover cannot be promoted into a multiplier-ball claim.

## Verification

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python -m pytest -q \
  tests/test_chapter6_wlc_fixed_mass_reduction.py \
  tests/test_check_chapter6_wlc_fixed_mass_reduction.py

PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_fixed_mass_reduction.py --mode full
```

The focused suite reports `5 passed`; the full checker reports

```text
remaining_transverse_allowance=758.081709853
uniform_reduced_multiplier_enclosed=0
transverse_semigroup_certified=0
fixed_mass_tensor_certified=0
continuum_source_enclosed=0
check=passed: Chapter 6 fixed-mass reduction source budget closed
```

## Claim boundary

Established:

- the exact one-high fixed-mass product rule (2);
- elimination of all high-direction multiplier derivatives;
- a complete finite-modal P2468 source reconstruction through third order;
- a positive nondecaying response budget at the source.

Not established:

```text
uniform_reduced_multiplier_enclosed=0
transverse_semigroup_certified=0
fixed_mass_tensor_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

The source Frobenius numbers are a validated finite-modal diagnostic, not yet
an Arb enclosure on the complete P2468 ball.  The remaining theorem has two
precise inputs: extend (3) uniformly over that ball and fit the mixed
derivatives of the decaying `S_n` channel inside the `758.08` allowance.
