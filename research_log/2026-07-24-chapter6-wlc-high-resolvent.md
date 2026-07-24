# Chapter 6 diffusion-weighted high-sector resolvent

## Result

The previous angular perturbation package bounded every reduced resolvent by
the global source gap.  That is correct but loses the strongest WLC
regularization: on Legendre degree `l`, rotational diffusion contributes

```text
- l(l+1)/(2 l_p).
```

The high sector above a cutoff `L` therefore has a resolvent that decreases as
`O(L^-2)`, provided the source field and its omitted tail remain bounded.  The
new result makes this suppression explicit and keeps the nonlinear source
claim conditional.

## Block theorem

Let `P_L` project onto the even Legendre modes through degree `L` and let
`Q_L=1-P_L`.  Write the exact transfer generator as

```text
G = Delta/(2 l_p) - h.
```

For `d_(L+2)=(L+2)(L+3)/(2 l_p)` and a projected-field bound `H_L`,

```text
sup spec(Q_L G Q_L) <= -d_(L+2) + H_L + epsilon_h.   (1)
```

Here `epsilon_h` is the already derived source-potential uncertainty.  If
`kappa` is the exact principal eigenvalue, the projected Ritz value gives

```text
kappa >= kappa_L - epsilon_h.                         (2)
```

Choose a Riesz circle of radius `r` inside a certified exact gap `Delta_*`.
The distance from the circle to the high-block spectrum is at least

```text
m_H =
  kappa_L - epsilon_h - r
  - [-d_(L+2) + H_L + epsilon_h].                     (3)
```

Let

```text
B_H <= ||Q_L G_L P_L|| + epsilon_h
```

be the low/high coupling bound.  The block resolvent identity

```text
Q_L R(z)
 = (z-Q_L G Q_L)^(-1)
   [Q_L + Q_L G P_L P_L R(z)]
```

then gives

```text
||Q_L R(z)||
 <= m_H^(-1) [1 + B_H / dist(z,spec G)].             (4)
```

On the half-gap circle `r=Delta_*/2`,

```text
dist(z,spec G) >= r,
||Q_L P_principal|| <= r sup_z ||Q_L R(z)||.         (5)
```

Equations (1)-(5) are dimension independent.  If `H_L`, `epsilon_h`, and
`B_H` remain bounded, equation (3) grows as `L^2/(2 l_p)`, so both the bare
high resolvent and the high row in equation (4) are `O(L^-2)`.

## Authoritative L60 constants

The Chapter 6 source uses

```text
L   = 60,
l_p = 10,
```

and the already checked stationary source, source-tail, and conditional-gap
package.  The resulting constants are

```text
d_62                         = 195.3
Delta_*                      = 0.517126545675327
r                            = 0.258563272837663
m_H                          = 194.005768711279
B_H                          = 0.965662366658216
||(z-QGQ)^(-1)||             <= 0.00515448590339707
||Q R(z)||                   <= 0.0244050662420282
||Q P_principal||            <= 0.00631025380135878
```

For comparison, the preceding global reduced-resolvent bound on the working
ball was about `0.669`.  The new estimate shows that using the global gap for
every insertion loses more than an order of magnitude in the `l>60` output
channel.

## Verification

The finite audit constructs an extended `2L` generator, samples its exact
Riesz circle, and checks both the high resolvent row and the high component of
the principal projector against equations (4)-(5).

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python -m pytest -q \
  tests/test_chapter6_wlc_high_resolvent.py \
  tests/test_check_chapter6_wlc_high_resolvent.py

PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_high_resolvent.py --mode full
```

The focused suite reports `12 passed`, and the full checker reports
`high_block_resolvent_closed=1`.

## Claim boundary

Established:

- a conditional, dimension-independent high-block resolvent theorem;
- explicit `O(L^-2)` diffusion suppression;
- the authoritative `L60` constants above;
- a finite extended-generator audit of the resolvent and projector bounds.

Not established:

```text
continuum_source_enclosed=0
continuum_coercivity=0
```

The theorem consumes the existing conditional source enclosure; it does not
prove the nonlinear infinite-dimensional source exists in the selected ball.
It also bounds the transfer generator, not the complete fixed-mass
free-energy Hessian.  The next mixed-response step must combine this high-row
suppression with the harmonic localization of a high-degree interaction
insertion and the reduced multiplier derivatives.
