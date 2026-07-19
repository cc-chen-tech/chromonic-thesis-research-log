# Chapter 5 Arb lower bound for the displayed L12 physical quotient

## Result

The baseline degree-12 susceptibility-normalized physical quotient has an
Arb-certified lower bound at the level of its displayed binary64 matrix:

```text
dimension                         = 88
reported finite ratio             = 0.424474538284
observed matrix minimum            = 0.424474538284
certified lower bound              = 0.42
minimum shifted-LDL pivot lower    = 0.108379131124
maximum shifted-LDL pivot radius   = 1.05146566727e-13
binary64 entries enclosed          = true
```

The result means that every exactly symmetric matrix in the declared
two-ULP entry box around the reconstructed normalized physical quotient obeys

```text
A_binary64 - 0.42 I > 0.                            (1)
```

It does not yet mean that the exact finite-modal WLC operator, or the
continuum operator, obeys (1).

## Interval LDL theorem used

For a symmetric interval matrix `A` and scalar `mu`, the checker applies the
unpivoted recurrence

```text
d_i = A_ii-mu-sum_(k<i) L_ik^2 d_k,
L_ji = [A_ji-sum_(k<i) L_jk L_ik d_k]/d_i.          (2)
```

Every input binary64 entry is converted to an Arb ball with radius at least
two binary64 ulps.  The same ball is assigned to both symmetric positions.
If every interval pivot in (2) has a strictly positive lower endpoint, every
point matrix in the entry box admits a positive diagonal `D` and is positive
definite.  Thus its minimum eigenvalue is strictly larger than `mu`.

The production checker uses

```text
mu             = 0.42,
precision      = 192 bits,
input radius   = 2 ulps per displayed matrix entry.
```

The implementation multiplies an Arb interval by itself instead of using the
integer-power operator.  `python-flint==0.9.0` returns `nan` for `x**2` on an
interval at the subnormal zero-ulp scale, while `x*x` gives the correct finite
ball.  A diagonal synthetic matrix reproduces and guards this path.

## Relation to the continuum budget

The previous finite-source high-tail diagnostic is approximately

```text
delta_tail = 0.224145337857.
```

If that number were independently promoted to an exact continuum-source tail
bound, the new displayed-matrix lower bound would leave

```text
0.42-delta_tail = 0.195854662143                    (3)
```

for source construction, low-block transfer, and Goldstone-projector errors.
Equation (3) is only a planning budget.  The finite marginal used to compute
`delta_tail` is not a continuum source enclosure, so the checker does not feed
either number into a positive continuum certificate.

## Claim boundary

Established:

```text
binary64_entries_enclosed=1
binary64_quotient_lower_bound_certified=1
```

Not established:

```text
upstream_finite_operator_enclosed=0
finite_difference_hessian_enclosed=0
exact_goldstone_quotient_enclosed=0
continuum_source_enclosed=0
continuum_goldstone_quotient_enclosed=0
continuum_coercivity=0
```

The distinction is substantive.  Arb encloses the matrix handed to it; it
does not retroactively enclose the non-interval WLC root, susceptibility,
finite-difference Hessian, or QR quotient used to construct that matrix.

## Reproduction

Use Python 3.10 or newer with the `rigorous` optional dependency:

```bash
python3.11 -m venv /tmp/chapter5-rigorous
/tmp/chapter5-rigorous/bin/pip install -e '.[dev,rigorous]'

PYTHONWARNINGS=error PYTHONPATH=src \
  /tmp/chapter5-rigorous/bin/python \
  scripts/check_chapter5_wlc_arb_quotient.py

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src \
  /tmp/chapter5-rigorous/bin/python -m pytest -q \
  tests/test_chapter5_wlc_arb_quotient.py \
  tests/test_check_chapter5_wlc_arb_quotient.py
```
