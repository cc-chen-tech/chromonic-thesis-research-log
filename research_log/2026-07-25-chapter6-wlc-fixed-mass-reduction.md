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
