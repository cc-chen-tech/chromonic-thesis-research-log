# Chapter 5 high-mode Cauchy-route no-go

## Result

The current dimension-free Cauchy-polydisk estimate cannot extend the
finite `P2,P4,P6,P8` ball certificate to all higher angular modes.  This is
an analytic no-go for that proof architecture, not a physical instability.

The authoritative exact-in-length `L=400` source gives

```text
rho_N                             = 2.365513476625477
source reduced multiplier        = 0.370015032931700
source angular principal gap     = 1.158366717873480
P10-and-higher embedding         = 0.707159195857702
full interaction embedding       = 1.927625579144212
available fourth-response budget = 42744.4924770529.
```

The slightly last-digit-dependent budget is recomputed from the physical
energy radius, the declared low-response variation budget, and the
independently certified center cubic tensor.  It agrees with the atlas ledger
at the displayed scientific precision.

## Analytic lower bound

For analytic fraction `0<a<1/4`, the inherited dimension-free transverse
semigroup bound has fourth-order prefactor

```text
[1/(1-2a)] [4/(a Delta)]^4 h_H h^3.
```

The scalar factor obeys

```text
1/[a^4(1-2a)] >= 512.
```

Indeed its logarithmic derivative is

```text
-4/a + 2/(1-2a),
```

which remains negative on `(0,1/4)`; the infimum is therefore its open
right-endpoint limit `512`.

The working ball contains the source.  Consequently no uniform angular-gap
lower bound on that ball can exceed the source gap.  We give the method the
optimistic source value `Delta=1.158366717873480` both in the Cauchy
denominator and as its transverse decay rate.  This minimizes the geometric
length sum.  We also discard every other nonnegative fixed-mass product-rule
term.  Even after all three favorable replacements,

```text
optimistic transverse fourth lower = 43171.0788698441
available fourth-response budget   = 42744.4924770529
strict excess                       =   426.5863927912.
```

Therefore changing only the analytic radius cannot make the current
embedding-plus-Cauchy estimate close.

## Numerical warning repair

The authoritative replay initially exposed false `divide by zero` warnings
from NumPy 2 / macOS Accelerate while assembling and applying the spectral
reduced resolvent.  The input eigenvalues, eigenvectors, inverse gaps, and
results were finite.  The Kato eigenjet now uses the same warning-safe
`numpy.dot` similarity-transform path as the Chapter 5 solver, validates all
inputs and outputs, and passes under `PYTHONWARNINGS=error`.  No warning was
suppressed.

## Claim boundary and next route

Closed:

```text
analytic-radius minimization                       = true
optimistic geometric lower reduction               = true
current embedding-plus-Cauchy route excluded       = true
```

Open:

```text
P10--P400 high sector certified                    = false
WLC degree-dependent Sobolev response certified    = false
continuum stationary source enclosed               = false
continuum coercivity                                = false
```

The result does not exclude a sharper comparison that uses the
`l(l+1)` WLC diffusion scale, a better operator embedding, or correlated
high-degree response tensors.  The next justified route is the existing
conditional `O(l^-5)` WLC/Sobolev reduction, for which the missing object is
an independently certified ordered-source response Sobolev constant.

## Reproduction

```bash
PYTHONPATH=src PYTHONWARNINGS=error .venv-rigorous/bin/python \
  scripts/check_chapter5_wlc_high_cauchy_no_go.py --mode full

PYTHONWARNINGS=error .venv-rigorous/bin/python -m pytest -q \
  tests/test_chapter5_wlc_high_cauchy_no_go.py \
  tests/test_check_chapter5_wlc_high_cauchy_no_go.py \
  tests/test_chapter6_wlc_principal_gauge.py
```
