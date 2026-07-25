# Chapter 6 sharp principal-projector derivative bound

## Missing response channel

The Chapter 6 principal gauge writes the normalized angular semigroup as

```text
exp[n C(x)] = P(x) + S_n(x),
```

where `P(x)` is the simple principal spectral projector and `S_n(x)` decays
exponentially in chain length.  The previous ballwise projector bounds were

```text
||P'||     <= 2 x,
||P''||    <= 12 x^2,
||P'''||   <= 120 x^3,
||P''''||  <= 1680 x^4,
x = E / Delta.
```

They followed a deliberately loose eigenvector recursion.  In particular,
the fourth-order constant left too little of the mixed-response budget for
the reduced fixed-mass multiplier and transverse semigroup.

## Half-gap Riesz contour

At any point of the physical ball, let `kappa` be the simple principal
eigenvalue and let the rest of the spectrum be at distance at least
`Delta>0`.  Use the circle

```text
Gamma = {z : |z-kappa| = Delta/2}.
```

Every point of `Gamma` is at distance at least `Delta/2` from the complete
spectrum, so

```text
||(z-G)^(-1)|| <= 2/Delta.                            (1)
```

For bounded self-adjoint directions `V_1,...,V_k`, differentiation of the
Riesz formula gives

```text
D^k P[V_1,...,V_k]
 = -(2 pi i)^(-1) integral_Gamma
     sum_(sigma in S_k)
       R V_(sigma 1) R ... V_(sigma k) R dz.          (2)
```

The contour length divided by `2 pi` is `Delta/2`.  Combining this with
equation (1), the `k!` permutations in equation (2), and submultiplicativity
gives the dimension-free multilinear bound

```text
||D^k P[V_1,...,V_k]||
 <= k! 2^k Delta^(-k) product_i ||V_i||,              (3)
```

for `1<=k<=4`.  On a repeated direction, equation (3) replaces the preceding
constants by

```text
(2, 8, 48, 384).
```

No polarization loss is used in (3): a mixed block is bounded directly by
putting the high-mode operator norm in one factor.

## Authoritative Chapter 6 constants

Using

```text
E_full = 2.0292267479275656,
E_high = 0.718335285742859,
Delta  = 1.4953070030993445,
```

equation (3) gives

```text
full fourth projector bound
  = 384 E_full^4 / Delta^4
  = 1302.36305647783,

one-high mixed fourth projector bound
  = 384 E_high E_full^3 / Delta^4
  = 461.029473059824.
```

The previous mixed projector number was `2017.00394463673`; the exact contour
optimization reduces it by the factor `1680/384 = 4.375`.  In the
factorization convention

```text
T_mixed <= (4^4/4!) C_mix E_high E_full^3,
```

the projector alone contributes the dimensionless majorant

```text
C_projector = 384 / [(4^4/4!) Delta^4]
            = 7.20080469117.
```

This lies below the previously derived total target
`C_mix<=42.1983300165`, but it is only one channel of the fixed-mass fourth
response.

## Verification

The implementation exposes
`chapter6_principal_projector_multilinear_bound`.  Tests check the repeated
direction constants, the one-high mixed product, input validation, and the
existing finite eigenjet against the sharper bounds.

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python -m pytest -q \
  tests/test_chapter6_wlc_principal_gauge.py \
  tests/test_check_chapter6_wlc_principal_gauge.py
```

The focused suite reports `21 passed`.

## Claim boundary

Established:

- the dimension-free Riesz bound (3) through fourth order;
- direct charging of one high-mode generator factor;
- the numerical mixed projector bound `461.029473059824`.

Still open:

- the principal-eigenvalue contribution to the fixed-mass potential;
- the reduced multiplier `mu=lambda-kappa` implicit derivatives;
- the endpoint amplitude and transverse-semigroup length sums;
- a complete P10--L60 mixed fourth-response certificate;
- continuous-source enclosure and continuum coercivity.

Therefore this result removes the dominant artificial projector constant but
does not by itself certify the fixed-mass mixed tensor.
