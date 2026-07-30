# Chapter 6 sharp infinite-generator source gap

## Result

The previous conditional source-isolation theorem charged the finite/tail
cross block linearly.  At the authoritative L60 source this used

```text
cross-block norm = 0.903144275893
```

as a direct subtraction from the angular gap, reducing the physical
operator-ball gap to

```text
old gap = 0.467126545675.
```

That loss is not intrinsic.  A block min-max argument charges the coupling
quadratically against the strongly negative rotational-diffusion tail.  With
an Arb-certified P120 finite spectrum, the new physical-ball gap is

```text
sharp gap = 1.36900898089,
improvement factor = 2.93070259776.
```

## Block min-max theorem

Split the known projected-source generator as

```text
H = [[A, B*],
     [B, C]],
```

where `A` contains the even Legendre modes through P120 and `C` contains the
tail beginning at P122.  Let `a2` be an upper bound for the second eigenvalue
of `A`, let `C<=c`, and let `||B||<=b`.

Choose the codimension-one subspace whose finite component is orthogonal to
the principal eigenvector of `A`.  Every vector `(x,y)` in that subspace
satisfies

```text
<x,Ax> + 2 Re <Bx,y> + <y,Cy>
 <= a2 ||x||^2 + 2 b ||x|| ||y|| + c ||y||^2.
```

The min-max principle therefore gives

```text
lambda_2(H)
 <= lambda_max([[a2,b],[b,c]])
 = 0.5 [a2+c+sqrt((a2-c)^2+4b^2)].                  (1)
```

The principal eigenvalue of the complete generator is at least the principal
eigenvalue of `A`, by using the finite principal vector as a trial state.
Subtracting equation (1) gives a rigorous known-source gap.

This replaces an `O(b)` penalty by the asymptotic penalty

```text
b^2/(a2-c),
```

which is small because rotational diffusion sends `c` far below the leading
two eigenvalues.

## Arb finite spectrum and tail

Every binary64 entry of the symmetric P120 finite matrix is enclosed by Arb.
All 61 eigenvalues are enclosed, and the principal interval is separated
from every other interval.  The certified leading data are

```text
finite principal lower = 1.64007243077960
finite second upper    = 0.0947654276802612.
```

The degree-60 known source field can couple P120 only through P180, so the
complete finite/tail cross block is present in the extended matrix.  The
tail bounds are

```text
P122 tail spectral upper = -747.749295734869
finite/tail cross norm   = 0.971422486024131.
```

Equation (1) yields

```text
known-source second upper = 0.0960272683541916
quadratic cross penalty   = 0.00126184067393048
known-source gap lower    = 1.54404516242541.
```

The unresolved stationary-source potential tail has operator norm at most

```text
epsilon_source = 0.0625180907656837.
```

Weyl's inequality reduces a spectral gap by at most twice this value.  The
physical perturbation ball has operator radius `rho=0.025`, producing

```text
exact conditional source gap = 1.54404516242541 - 2 epsilon_source
                             = 1.41900898089404

uniform working-ball gap     = 1.41900898089404 - 2 rho
                             = 1.36900898089404.
```

## Verification

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python -m pytest -q \
  tests/test_chapter6_wlc_high_resolvent.py \
  tests/test_check_chapter6_wlc_high_resolvent.py \
  tests/test_check_chapter6_wlc_sharp_source_gap.py

PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_sharp_source_gap.py --mode full
```

The focused suite reports `28 passed`, and the authoritative checker reports

```text
quadratic_cross_penalty_used=1
uniform_ball_gap_lower=1.36900898089
continuum_source_enclosed=0
check=passed: sharp Chapter 6 source gap closed
```

## Consequence for the high response

Using the already certified aggregate P8-and-higher interaction embedding

```text
E_high = 0.718335285743
E_full = 2.02922674793,
```

the dimension-independent fourth projector bound becomes

```text
384 E_high E_full^3 / gap^4 = 656.182993778.
```

This is below both the mixed fourth-response target `2701.73608171` and the
quadratic ceiling `4600.03220402`.  A separate checker must still transfer
this gap into every principal derivative channel and must keep the
fixed-mass multiplier, endpoint, and transverse-semigroup terms separate.

## Claim boundary

Established:

- Arb enclosure and separation of the leading two P120 eigenvalues;
- the block min-max second-eigenvalue bound;
- complete known-field finite/tail coupling through P180;
- the conditional working-ball gap `1.36900898089404`.

Not established:

```text
continuum_source_enclosed=0
fixed_mass_tensor_certified=0
continuum_coercivity=0
```

The result is conditional on the existing projected stationary source and its
certified potential-tail envelope.  It does not prove the nonlinear
infinite-dimensional source exists.
