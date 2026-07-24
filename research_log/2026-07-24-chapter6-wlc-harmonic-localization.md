# Chapter 6 harmonic localization of one continuum-high insertion

## Result

The diffusion-weighted high resolvent becomes useful only after proving that a
continuum-high interaction insertion must enter the high angular sector.  The
spherical-harmonic triangle rule supplies exactly that statement.

With low cutoff `L=60`, every multiplication field supported on degrees
`l>120` obeys

```text
P_60 V_>120 P_60 = 0.                                (1)
```

Combining equation (1) with the uniform working-ball high-resolvent theorem
reduces the fourth principal-projector response for one `l>120` insertion by
the factor

```text
0.0126619636855.
```

For the authoritative Chapter 6 interaction embeddings, the resulting
projector-channel bound is `151.781557145`, compared with the unlocalized
Riesz bound `11987.2052168`.

The same support identity closes the first principal-eigenvalue response:

```text
|D kappa[V_>120]| <= 0.0126617123159 ||V_>120||.
```

It also closes the mixed second derivative:

```text
|D^2 kappa[V_>120,V]|
 <= 0.0810624074026 ||V_>120|| ||V||.
```

The third and fourth principal derivatives now close as well.  The resulting
authoritative bounds are

```text
|D^3 kappa[V_>120,V,V]| <= 1.36011702070350
generic gap-only bound          = 107.417542372703

|D^4 kappa[V_>120,V,V,V]| <= 70.9011944863797
generic gap-only bound            = 5599.54176522006.
```

## Selection rule

For spherical harmonics, a matrix element of a multiplication field contains
a Gaunt coefficient

```text
integral Y_jm Y_ln Y_kr.
```

It vanishes unless the triangle inequality `l<=j+k` holds.  If both external
states lie in degrees at most `L`, then `j+k<=2L`.  Consequently every field
harmonic with `l>2L` has zero low-to-low block, proving equation (1).  The
same argument includes all magnetic quantum numbers and is not restricted to
the axisymmetric Legendre sector.

## Localized resolvent pair

Let `P=P_L`, `Q=1-P`, and suppose on a Riesz circle

```text
||R(z)||   <= g,
||Q R(z)|| <= a,
||R(z) Q|| <= a.
```

The last two bounds are equal because the generator is self-adjoint and the
contour is closed under complex conjugation.  Decompose one high insertion:

```text
R V_high R
 = R P V_high Q R
 + R Q V_high P R
 + R Q V_high Q R,
```

where the missing `R P V_high P R` term is zero by equation (1).  Therefore

```text
||R V_high R||
 <= (2 g a + a^2) ||V_high||.                        (2)
```

For one high direction and `k-1` arbitrary directions, the Riesz formula gives

```text
||D^k P[V_high,V_2,...,V_k]||
 <= k! r (2 g a+a^2) g^(k-1)
    ||V_high|| product_(i=2)^k ||V_i||,               (3)
```

for `1<=k<=4`.  The generic bound replaces `(2ga+a^2)` by `g^2`.

## Authoritative constants

On the complete field ball of operator radius `0.025`,

```text
r = 0.233563272837663,
g = 4.28149506491564,
a = 0.0270208024675182.
```

Thus

```text
2 g a + a^2 = 0.232108988595467,
g^2           = 18.3311999908969,
ratio         = 0.0126619636854505.
```

The exact-plus-envelope Onsager tail above degree 120 gives

```text
E_>120 = 0.177882478822280,
E_full = 2.02922674792757.
```

Putting one `E_>120` direction and three `E_full` directions into equation
(3) yields

```text
localized fourth projector bound = 151.781557145076,
generic fourth projector bound   = 11987.2052167931.
```

For the normalized principal eigenfunction `psi=p+q`, split at degree 60,
the projector theorem gives

```text
||q|| <= 0.00631106705901356.
```

Because the low-to-low block of `V_>120` vanishes,

```text
|D kappa[V_>120]|
 = |<psi,V_>120 psi>|
 <= [2 ||q|| sqrt(1-||q||^2) + ||q||^2] ||V_>120||
 <= 0.0126617123158765 ||V_>120||.                    (4)
```

For the complete continuum interaction-energy unit ball this is

```text
|D kappa| <= 0.00225229677288270.
```

Let `S` be the reduced resolvent at the principal eigenvalue.  The contour
formula for `S` and the high-row theorem give

```text
||S Q_60|| <= 0.0270208024675182,
||S||      <= 1/Delta_rho
             = 2.14074753245782.
```

Since `V_>120 P_60 psi` is high and
`||Q_60 psi||<=0.00631106705901356`,

```text
||S V_>120 psi||
 <= [0.0270208024675182
     + 2.14074753245782 * 0.00631106705901356]
    ||V_>120||
 = 0.0405312037012773 ||V_>120||.
```

The two symmetric terms in the principal second derivative therefore obey

```text
|D^2 kappa[V_>120,V]|
 <= 0.0810624074025545 ||V_>120|| ||V||.              (5)
```

At the authoritative interaction embeddings, equation (5) gives

```text
|D^2 kappa| <= 0.0292606014235374,
```

whereas the generic gap-only estimate is `1.54546508801799`.

## Higher principal derivatives

For a simple normalized eigenvector, write

```text
P = |psi><psi|.
```

A mixed derivative `D^m P` is a Leibniz sum of at most `2^m` rank-one
operators.  Therefore

```text
rank(D^m P) <= 2^m,
||D^m P||_1 <= 2^m ||D^m P||.                         (6)
```

Differentiating `D kappa[V]=tr(PV)` and applying the trace duality inequality
gives

```text
|D^(m+1) kappa[V_high,V_2,...,V_(m+1)]|
 <= 2^m ||V_(m+1)||
    ||D^m P[V_high,V_2,...,V_m]||.                    (7)
```

Equation (3) supplies the localized projector norm in equation (7).  For
`m=2,3`, respectively,

```text
|D^3 kappa| <= 1.36011702070350
|D^4 kappa| <= 70.9011944863797.                      (8)
```

Both retain the same localization ratio `0.0126619636854505` relative to
their generic Riesz bounds.  This is a conditional principal-channel theorem
on the working operator ball; it does not by itself assemble the fixed-mass
fourth tensor.

## Verification

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python -m pytest -q \
  tests/test_chapter6_wlc_harmonic_localization.py \
  tests/test_check_chapter6_wlc_harmonic_localization.py

PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_harmonic_localization.py --mode full
```

The focused suite reports `17 passed`, and the authoritative checker closes
the localized projector channel and all principal-eigenvalue channels through
fourth order.

## Claim boundary

Established:

- the full-sphere support identity `P_L V_>2L P_L=0`;
- the localized resolvent-pair bound (2);
- the mixed projector bound (3) through fourth order;
- the first principal-eigenvalue high response (4);
- the mixed second principal-eigenvalue response (5);
- the mixed third and fourth principal-eigenvalue responses (6)--(8);
- the authoritative `l>120` numerical constants.

Not established:

```text
fixed_mass_tensor_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

This closes the continuum-high principal-projector channel and every
principal-eigenvalue derivative needed through fourth order.  The full
fixed-mass fourth response still contains implicit derivatives of the reduced
multiplier, endpoint amplitudes, and the transverse semigroup.  Those terms
must consume the same harmonic localization before the continuum mixed tensor
can be certified.
