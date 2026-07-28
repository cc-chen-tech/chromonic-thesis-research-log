# Chapter 5 exact retained full-sphere Gaunt transfer

## Result

At the baseline `l_p=10` source, the degree-12 finite full-sphere response
atlas has been rebuilt from analytic real-spherical-harmonic triple products
rather than numerical sphere quadrature. All 25 signed-order blocks retain
the Arb-certified rotation-reduced separation

```text
I-B_m >= 0.4
```

on the same finite-center physical complement used by the preceding atlas.
This closes the retained-coefficient provenance gate. It does not transfer
the center to the exact stationary source and does not control degrees 14 and
above.

## Exact coefficient construction

The real basis is normalized in `dOmega/(4 pi)`. Positive signed order uses a
cosine and negative signed order uses a sine. For one triple of modes, the
azimuthal average is evaluated exactly by multiplying the finite Fourier
coefficients of `1`, `cos(m phi)`, or `sin(m phi)` and selecting total
frequency zero.

For magnitude `m`, the remaining polar factor is

```text
(-1)^m (1-x^2)^(m/2) d^m P_l(x)/dx^m.
```

A nonzero azimuthal average forces the sum of the three magnitudes to be even.
The product is therefore a polynomial with rational coefficients. Its
normalized integral over `[-1,1]` is rational, while the three basis
normalizations contribute one square root of a rational. Arb encloses that
square root directly. No angular quadrature or fitted tolerance enters the
coefficient theorem.

Permutation symmetry reduces the degree-12 calculation to

```text
retained modes                  = 91
independent Gaunt coefficients = C(93,3) = 129766.
```

Every exact coefficient is contained in the one-ULP ball around the binary64
center passed to the response code.

## Composite generator and interaction weights

Coefficientwise enclosure alone does not automatically enclose the generator
after the source field is contracted with the Gaunt tensor. The checker
therefore recomputes each retained generator entry in Arb,

```text
G_ab = -l_a(l_a+1)/(2 l_p)
       - sum_c w_c <Y_c Y_a Y_b>,
```

then recenters the complete sum into a one-ULP binary64 input ball. It also
evaluates the exact even-degree Onsager coefficient

```text
kappa_(2n)
= -pi (2n)! (2n-2)!
  / [2^(4n+1) (n!)^2 (n-1)! (n+1)!]
```

in Arb before forming the response weight `-2 rho kappa_l`.

The production ledger is

```text
source-cache signature
  = 29117930dca121996003f70c1820aaafe7d4459eca138b32889936290c6e1ff5
maximum exact Gaunt radius       = 1.41739770650e-38
maximum Gaunt input radius       = 2.22044605752e-16
quadrature-to-analytic defect    = 6.17839113204e-14
maximum exact generator radius   = 3.15013487356e-37
maximum generator input radius   = 1.77635684933e-15
maximum exact weight radius      = 2.33832036633e-39
maximum weight input radius      = 5.55111515415e-17
activity residual                = 4.78506123613e-14
projected field residual         = 1.46128248320e-7
spectral-gap lower bound         = 0.366314921998
signed-order selection defect    = 0
```

All 245 exact-in-aggregate-length directional response jets close. The
largest response-entry radius is `4.12025196913e-13`.

## Claim boundary

Established:

```text
exact_retained_gaunt_transferred=true
exact_retained_operator_transferred=true
finite_center_rotation_reduced_atlas_certified=true
```

Not established:

```text
exact_stationary_source_transferred=false
continuum_high_tail_enclosed=false
continuum_coercivity=false
```

“Exact retained Gaunt” means that the projection of continuum spherical
harmonic multiplication onto modes through degree 12 uses analytic
coefficients. It does not mean that the response of omitted modes has been
bounded. The displayed center is still the degree-12 projection of the
authoritative degree-400 approximation and has a nonzero field residual.

## Reproduction

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src:. PYTHONWARNINGS=error \
  .venv/bin/python \
  scripts/check_chapter5_wlc_arb_full_sphere_exact_gaunt.py

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src:. PYTHONWARNINGS=error \
  .venv/bin/python -m pytest -q \
  tests/test_chapter5_wlc_exact_full_sphere.py \
  tests/test_check_chapter5_wlc_arb_full_sphere_exact_gaunt.py
```
