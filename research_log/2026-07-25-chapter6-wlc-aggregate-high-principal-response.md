# Chapter 6 aggregate P8-and-higher principal response

## Result

The sharp conditional source gap removes the need to certify P10, P12, P14,
P16, and P18 separately in the principal/projector channels.  Combine

```text
uniform working-ball gap = 1.36900898089404
aggregate P8+ embedding  = 0.718335285742859
full interaction embedding = 2.02922674792757.
```

Then every unit interaction-energy direction supported on P8 and higher,
including arbitrary combinations of finite and continuum modes, has the
following mixed projector bounds through fourth order:

```text
order 1:   1.04942377408
order 2:   6.22207398784
order 3:  55.3363745888
order 4: 656.182993778.
```

The corresponding principal-eigenvalue response bounds are

```text
order 1:   0.718335285743
order 2:   2.12951879228
order 3:  50.5039958548
order 4: 898.320411592.
```

Both fourth-order numbers lie below the mixed fixed-mass response target

```text
target = 2701.73608171.
```

This closes the aggregate high principal/projector response.  It does not
close the complete fixed-mass fourth tensor.

## Projector theorem

For a simple principal eigenvalue with uniform spectral gap `Delta`, the
half-gap Riesz contour gives

```text
||D^k P[V_1,...,V_k]||
 <= k! 2^k Delta^(-k) product_i ||V_i||.             (1)
```

Take one direction from the complete P8-and-higher energy sector and the
remaining directions from the full interaction-energy space:

```text
||V_high|| <= E_high = 0.718335285742859,
||V_i||    <= E_full = 2.02922674792757.
```

Equation (1) yields the four projector bounds above.  In particular,

```text
||D^4 P[V_high,V,V,V]||
 <= 384 E_high E_full^3 / Delta^4
 = 656.182993778.                                    (2)
```

No Legendre cutoff, polarization loss, or independent-mode union bound is
used in equation (2).

## Principal response

For the normalized principal projector `P=|psi><psi|`,

```text
D kappa[V] = tr(P V).
```

The mixed second derivative has the standard reduced-resolvent bound

```text
|D^2 kappa[V_high,V]|
 <= 2 E_high E_full / Delta.
```

For higher orders, the finite-rank identities

```text
rank(D^2 P) <= 4,
rank(D^3 P) <= 8
```

and trace duality give

```text
|D^3 kappa[V_high,V,V]|
 <= 4 E_full ||D^2 P[V_high,V]||,

|D^4 kappa[V_high,V,V,V]|
 <= 8 E_full ||D^3 P[V_high,V,V]||.                 (3)
```

Equations (1)--(3) produce the certified principal bounds.

## Consequence for the finite-low route

The P10/P12 source-center and source-fiber Arb calculations remain valid
local checks, and the P14--P60 harmonic-localization theorem remains a sharper
degree-resolved result.  They are no longer required to close the aggregate
principal/projector budget:

```text
P8--P60 finite combinations: covered by E_high
all even degrees above P60:  covered by the analytic embedding tail
cross combinations:         covered directly by the multilinear product.
```

Thus the remaining fixed-mass obstruction should not be described as a
P10/P12/P18 principal-projector problem.

## Verification

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python -m pytest -q \
  tests/test_chapter6_wlc_principal_gauge.py \
  tests/test_check_chapter6_wlc_principal_gauge.py \
  tests/test_check_chapter6_wlc_one_high_principal_response.py \
  tests/test_chapter6_wlc_high_resolvent.py \
  tests/test_check_chapter6_wlc_sharp_source_gap.py

PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_one_high_principal_response.py --mode full
```

The focused suite reports `49 passed`.  The authoritative checker reports

```text
aggregate_high_response_certified=1
projector_fourth_upper=656.182993778
principal_fourth_upper=898.320411592
fixed_mass_tensor_certified=0
continuum_source_enclosed=0
check=passed: aggregate Chapter 6 high principal response closed
```

## Claim boundary

Established:

- one P8-or-higher projector insertion through fourth order;
- one P8-or-higher principal-eigenvalue insertion through fourth order;
- arbitrary finite/continuum high-mode combinations in the interaction-energy
  norm;
- positive fourth-order margins against the mixed response target.

Not established:

```text
fixed_mass_tensor_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

The reduced fixed-mass multiplier, endpoint amplitudes, and normalized
transverse semigroup remain.  Those terms must now be bounded using the same
sharp gap and aggregate high embedding.
