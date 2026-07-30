# Chapter 5 WLC: authoritative P10 one-high production tensor

## Scope

This record supplements the general correlated one-high identity with the
source-specific `l_p=10`, retained-`P100`, `L=400` Chapter 5 calculation.
The high direction is energy-normalized `P10`; the common directions lie in
the four-dimensional `(P2,P4,P6,P8)` energy frame.  Aggregate length is
summed exactly through the resolvent.

The dedicated source checker gives

```text
D_(P10) D_(P2)^3 F
in [-0.00620853295555,-0.00614534556365].
```

The common fixed-mass multiplier path and one-high Arb response both close.
This is one tensor entry, not a uniform high-sector theorem.

## Exact reconstruction

A homogeneous cubic in four common coordinates has 20 coefficients.  The
production runner uses 20 integer directions with an exact rational inverse:

```bash
PYTHONPATH=src:. PYTHONWARNINGS=error .venv/bin/python \
  scripts/run_chapter5_wlc_one_high_p10_directions_l400.py \
  --max-new-directions 1
```

Every completed direction is written atomically with the source, design and
runtime signatures.  The production checkpoint is now complete at `20/20`;
every fixed-mass path and every one-high response interval closed under
`PYTHONWARNINGS=error`.

The four pure axes are:

| Common direction | Arb lower | Arb upper |
|---|---:|---:|
| `P2` | `-0.00620853295555` | `-0.00614534556365` |
| `P4` | `-0.00313702463609` | `-0.00313139092213` |
| `P6` | `4.79524480834e-06` | `6.06455919172e-06` |
| `P8` | `0.000159340123218` | `0.000159932391853` |

The first signed pair is

```text
Q(P2+P4) in [-0.0391804586835,-0.0390023322396]
Q(P2-P4) in [ 0.0043548835601, 0.00441676947599],
```

where `Q(v)=D_(P10)D_v^3F`.  Exact interval combinations give

```text
[P2^2 P4] Q in [-0.0186672231576,-0.0185415832638]
[P2 P4^2] Q in [-0.0112674419981,-0.0110842484263].
```

The next signed pair is

```text
Q(P2+P6) in [-0.0229321075168,-0.0228125900902].
Q(P2-P6) in [ 0.00903614305201,0.00911760276364].
```

Exact interval combinations now separate the two cross coefficients:

```text
[P2^2 P6] Q in [-0.0160309196994,-0.0159291618159]
[P2 P6^2] Q in [-0.000802636668745,-0.000638960707730].
```

Equivalently, after dividing by the cubic permutation factor three, the
corresponding symmetric tensor entries obey

```text
T(P10,P2,P2,P6) in [-0.00534363989980,-0.00530972060530]
T(P10,P2,P6,P6) in [-0.000267545556248,-0.000212986902577].
```

## Claim boundary

The cross terms are comparable to the pure axes, so an axis-only estimate is
invalid.  The low-unit-sphere flag remains false until all 20 direction
intervals close and the exact interval reconstruction is evaluated.

This calculation does not by itself enclose:

```text
all P10 common directions = 0
P12 and higher one-high directions = 0
two-, three-, or four-high sectors = 0
outward fifth response on the working ball = 0
continuum source = 0
continuum coercivity = 0
```

## Completed tensor and P10 sector budget

The complete replay reconstructs all 20 cubic coefficients through the exact
rational inverse.  Two different norms are reported:

```text
low-sphere polynomial absolute upper = 0.0402331068647
low cubic Frobenius upper             = 0.0195041718303
```

The second value restores the symmetric tensor multiplicity.  If
`c_alpha` is a cubic monomial coefficient and

```text
m_alpha = 3! / product_i alpha_i!,
```

then the ordered low-slot Frobenius contribution is
`c_alpha^2/m_alpha`.  The distinguished P10 direction can occupy any of the
four symmetric fourth-order slots, so the complete one-high sector gains the
factor `sqrt(4)=2`:

```text
P10 one-high sector Frobenius upper = 0.0390083436606
uniform fourth-response target      = 46.5
P10 sector budget positive          = true
```

The margin factor is about `1192`.  Thus the complete source-center P10
one-high sector is rigorously too small to exhaust the declared low-variation
budget.  This is a substantive closed sub-gate: it replaces the earlier
single `P10/P2^3` entry and the partial 20-direction ledger by a full
four-mode tensor certificate.

It still does not establish:

```text
P10 response uniformly over the finite P2468 ball = 0
P12-and-higher one-high comparison                = 0
P12-and-higher multihigh sectors                  = 0
finite P2468 ball                                 = 0
continuum source                                  = 0
continuum coercivity                              = 0
```
