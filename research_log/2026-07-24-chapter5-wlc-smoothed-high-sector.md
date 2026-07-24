# Chapter 5 WLC-smoothed high-sector theorem

## Question

The earlier continuum occupation estimate bounds the ordered fixed-mass
response uniformly in `L2`. Combining that estimate with the Onsager
eigenvalue alone gives an `O(L^-3)` high-angular-sector bound, which is much
too large at the low cutoffs useful for the full-sphere quotient. The WLC
propagator is rotationally elliptic, so the response should supply two
additional angular derivatives. This record separates the exact operator
consequence of that smoothing from the still-open source-specific constant.

## Response Sobolev premise

Let `S` be the positive, self-adjoint fixed-molecular-density response on the
nonconstant apolar angular space. The required ordered-source estimate is

```text
<g,Sg> <= C_WLC <g,(-Delta)^(-1)g>.                  (1)
```

Equivalently,

```text
||(-Delta)^(1/2) S (-Delta)^(1/2)|| <= C_WLC.        (2)
```

The constant in (1) must come from an independent WLC heat-semigroup,
resolvent, or interval enclosure. A finite-cutoff fit or a user-supplied
number is not by itself a certificate.

The fixed-mass reduction cannot make this upper bound worse. Before eliminating
the activity multiplier, write the joint positive response of the angular
observable and molecular count as

```text
[ S_gc  b ]
[ b*    c ],       c>0.
```

The fixed-mass response is its Schur complement

```text
S = S_gc - b b*/c.                                  (3)
```

Hence `0 <= S <= S_gc` as quadratic forms. Any independently proved
`H^-1 -> H^1` bound for the grand response therefore also bounds the physical
fixed-mass response. This is an exact order statement, not a numerical
approximation.

## High-sector theorem

Above degree two the attractive angular interaction has diagonal magnitude

```text
A_l^2 = 2 d rho (-kappa_l),
```

where `kappa_l<0` is the even Onsager eigenvalue. Let `Q_L` project onto even
harmonics with `l>L`. Inserting the two Sobolev half-weights in the positive
form gives

```text
||Q_L A S A Q_L||
 <= C_WLC max_(even l>L) 2 d rho (-kappa_l)/(l(l+1)). (4)
```

Equation (4) is the interaction-whitened high block used by the stationary
source contraction. Although the unprojected positive operators `A S A` and
`S^(1/2) A^2 S^(1/2)` have the same nonzero spectrum, an angular projector
need not commute with `S^(1/2)`. The separate Fredholm Galerkin-tail and
Goldstone-quotient transfers therefore remain open rather than being inferred
from (3).

Write the first omitted degree as `l=2m`. The exact Onsager recurrence is

```text
(-kappa_(l+2))/(-kappa_l)
 = (4m^2-1)/(4(m+1)(m+2)) < 1.                       (5)
```

The additional inverse-Laplacian ratio is

```text
l(l+1)/((l+2)(l+3)) < 1.                             (6)
```

Therefore the maximum in (4) is attained at `l=L+2`. Since
`-kappa_l=O(l^-3)`, the complete interaction-response ratio is `O(l^-5)`.
No angular-tail fit is used.

## Executable certificate

The implementation is

```text
Chapter5WLCSmoothedHighSectorCertificate
evaluate_chapter5_wlc_smoothed_high_sector(...)
```

It reports both the numerical inequality for a supplied `C_WLC` and whether
that constant is independently marked as certified. The production gate is
the conjunction of the two. Consequently, even an arbitrarily small
uncertified constant leaves the result open.

For the baseline nematic density

```text
rho_N = 2.365513476625477, d = 1,
```

the exact first-omitted interaction/Sobolev ratios are:

| retained `L` | first high `l` | ratio multiplying `C_WLC` | largest `C_WLC` allowed by a unit contraction gate |
|---:|---:|---:|---:|
| 2 | 4 | 2.90292178130e-3 | 3.44480518366e2 |
| 4 | 6 | 4.31982407932e-4 | 2.31490908342e3 |
| 8 | 10 | 3.78843662865e-5 | 2.63961126454e4 |
| 20 | 22 | 8.24298955518e-7 | 1.21315208919e6 |
| 40 | 42 | 3.41650584817e-8 | 2.92696703720e7 |
| 100 | 102 | 4.18248392586e-10 | 2.39092371358e9 |

For scale only, the step- and symmetry-inflated finite diagnostics are
`305.440067`, `364.310322`, and `380.798709` at `L=12,20,40`,
respectively. The production scan uses the last value and the declared
high-block target `0.1`, rather than the much weaker unit contraction gate.
It first passes above retained `P6`; retaining through `P8` gives conditional
bound `0.01443`, about a factor of seven inside the target. These finite
values are deliberately not promoted to a continuum ordered-source
certificate.

## Claim boundary and next lemma

Closed:

- the conditional response-Sobolev high-sector inequality;
- the exact first-omitted-mode maximum;
- the `O(L^-5)` rate;
- fail-closed production logic and the baseline admissible-constant scan.

Open:

- a rigorous ordered-source value of `C_WLC`;
- low/high cross-block and Goldstone-quotient errors needed by the final
  continuum min-max certificate;
- continuum `q=0` coercivity itself.

The next proof target is now precise: establish (1) at the baseline ordered
source by combining the WLC elliptic generator, the normalizable all-length
resolvent, and certified multiplier bounds. It is not necessary to run the
35-direction low-sphere calculation before this constant is known.

## Reproduction

```bash
PYTHONWARNINGS=error PYTHONPATH=src python3 \
  scripts/check_chapter5_wlc_smoothed_high_sector.py --mode full
python3 -m pytest -q \
  tests/test_chapter5_wlc_smoothed_high_sector.py \
  tests/test_check_chapter5_wlc_smoothed_high_sector.py
```

The authoritative checker currently ends with:

```text
check=passed: WLC-smoothed high-sector theorem closed; ordered response constant open
```
