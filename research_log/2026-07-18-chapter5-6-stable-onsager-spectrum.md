# Chapter 5/6 stable Onsager spectrum rebaseline

## Question

The shifted-activity theorem produced a finite contraction crossing at source
degrees 40 and 60.  Before using those rows in a continuum proof, the source
must solve the intended projected Onsager equation at the same high degrees.

The audit found that the shared kernel spectrum did not satisfy this
requirement.  Its low-degree values were correct, but its high-degree
evaluation was numerically unstable.

This note records the repair and regenerates the complete finite evidence.

## Exact spectrum

For the half-range apolar Onsager operator,

```text
kappa_0 = pi/4,
kappa_(2n+1) = 0,

kappa_(2n)
 = - pi (2n)! (2n-2)!
     / [2^(4n+1) (n!)^2 (n-1)! (n+1)!],   n >= 1.   (1)
```

The stable implementation evaluates

```text
log(-kappa_(2n))
 = log(pi) + lgamma(2n+1) + lgamma(2n-1)
   - (4n+1) log(2)
   - 2 lgamma(n+1) - lgamma(n) - lgamma(n+2).        (2)
```

Consecutive values obey

```text
kappa_(2n) / kappa_(2n-2)
 = (2n-3)(2n-1) / [4n(n+1)],   n >= 2.              (3)
```

The public `onsager_legendre_eigenvalue` now uses (2), and the Chapter 6
closed-form helper delegates to that public primitive.

## Failure mechanism

The old implementation converted `P_l` from the Legendre basis to the
monomial basis and contracted the resulting large alternating coefficients
with exact moments.  That representation suffers catastrophic cancellation.

| degree | old monomial evaluation | corrected value |
|---:|---:|---:|
| 30 | `-3.52783827111e-5` | `-3.53259513361e-5` |
| 40 | `+6.44922256470e-5` | `-1.50729408645e-5` |
| 60 | `+9.82906250000e2` | `-4.51841477635e-6` |
| 80 | `-4.82893332480e10` | `-1.91758577559e-6` |

The sign first became wrong at degree 40 and the magnitude then grew
catastrophically.  The exact spectrum remains negative and decays as
`-l^-3`.

This defect entered the projected WLC residual through

```text
r_l = h_l - 2 d M kappa_l f_l.                       (4)
```

Roundoff-sized high ODF modes were multiplied by the corrupted `kappa_l`.
For the old L60 source, the apparent lifted high residual reached about
`2.8e6` at lift 100 and `1.0e14` at lift 120.  This was numerical
amplification, not a physical long-chain or angular instability.

## Stable-spectrum gates

The new tests require:

- exact constants at degrees 0, 2, and 4;
- odd modes equal to zero;
- negativity through degree 4000;
- recurrence (3) through degree 4000;
- direct log-gamma agreement at degrees 20 through 400;
- exact equality between the common ODF primitive and the Chapter 6 helper.

The production checker evaluates the common spectrum through degree 120.  Its
maximum direct formula relative error is zero at binary64 precision, and the
maximum recurrence error is

```text
1.92845739377e-13.
```

## Corrected source lift

The fixed-density L60 source was regenerated after the repair.  Its finite
root diagnostics are

```text
max residual = 4.00588219895e-13,
S            = 0.771272336071.
```

Embedding this corrected source in larger bases gives:

| lift degree | low residual norm | high residual norm | mass residual |
|---:|---:|---:|---:|
| 80 | `3.05653638269e-13` | `3.09190952160e-17` | `1.54623494970e-12` |
| 100 | `1.70940054432e-14` | `4.35242856386e-18` | `5.12500633366e-13` |
| 120 | `8.00871485458e-13` | `1.20026963421e-16` | `4.70856924596e-12` |

The spurious high-sector growth has disappeared.  These are still finite
lift diagnostics, not an outward Newton enclosure.

## Corrected production crossing

The authoritative source continuation was regenerated through

```text
12, 16, 20, 24, 32, 40, 48, 60.
```

For each production degree, the shifted field error is the unconditional
source tail and the transfer cutoff is `N=L+60`.

| source `L` | root residual | source tail | shifted cap | contraction threshold | contraction |
|---:|---:|---:|---:|---:|---:|
| 20 | `3.97353757078e-13` | `0.178955040303` | `4963.48101953` | `383.315811384` | `12.9488032377` |
| 40 | `4.03175790149e-13` | `0.0926574675218` | `489.692956477` | `2591.14720196` | `0.188986930617` |
| 60 | `4.00588219895e-13` | `0.0625180907657` | `289.760571883` | `8245.94245015` | `0.0351397761547` |

Thus the corrected calculation preserves the finite crossing:

```text
L20: noncontractive,
L40: contractive,
L60: contractive.
```

The numerical caps change only below the displayed precision because the
ordered source is dominated by low modes.  Nevertheless, this table
supersedes the production table in the earlier shifted-occupation note: the
earlier L40/L60 roots were generated with a corrupted high-degree residual
spectrum and could not support a proof claim.

## Claim ledger

Established:

- the common Chapter 5/6 Onsager spectrum is stable at all tested degrees;
- the corrected projected roots close through L60;
- the L60 finite source lift no longer has spurious high residual growth;
- the finite shifted-occupation contraction crossing survives correction.

Still open:

```text
low_projection_certified=0
reference_transfer_enclosed=0
source_specific_p2_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

Finite lift residuals do not certify existence of a nearby infinite source.
Transfer-cutoff agreement does not enclose the omitted continuum transfer
sector.

## Next proof target

The continuum package can now use a correct source:

1. exploit the `l(l+1)/(2 l_p)` diffusion diagonal and finite bandwidth of
   multiplication by the L60 field to enclose the projected-reference
   transfer tail;
2. use the resulting occupation cap to bound the nonlinear source derivative;
3. combine a finite low-block approximate inverse with the contractive high
   block in a Newton-Kantorovich radius.

Only after both steps close may the low projection and source-specific
second-moment cap be promoted.

## Reproduction

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 \
  scripts/check_chapter6_wlc_spectrum_rebaseline.py --mode full

PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 \
  scripts/check_chapter6_wlc_shifted_occupation.py --mode full

PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_spectrum_rebaseline.py \
  tests/test_chapter6_wlc_shifted_occupation.py \
  tests/test_chapter6_wlc_source_tail.py \
  tests/test_chapter6_terminal_theorem.py \
  tests/test_chapter5_wlc_infinite.py
```
