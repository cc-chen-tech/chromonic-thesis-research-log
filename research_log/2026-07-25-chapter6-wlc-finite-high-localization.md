# Chapter 6 nested localization of the finite P18--P60 sector

## Result

The first degree-by-degree localization attempt projected the authoritative
source itself at each lower cutoff `J`.  It therefore replaced the known
source coefficients between `J+2` and `60` by the universal stationary-source
tail.  At `J=12` that artificial uncertainty almost exhausted the spectral
gap and produced a useless P26 projector bound of order `10^9`.

The corrected proof keeps the complete L60 source field exact, splits the
transfer generator only after forming it, and sends just the sector above
P120 to the diffusion tail.  It closes the projector and every principal
channel through fourth order from P18 onward.  The P26 fourth-projector bound
becomes

```text
1916.98304086.
```

Every even degree from P22 through P60 lies below the correlated quadratic
ceiling `4600.03220402` in the projector channel.  P26 onward also lies below
the diagnostic one-high scalar target `2701.73608171`.

This does not certify the complete fixed-mass tensor.  It removes the
principal-projector budget obstruction from P22--P60.  P18 and P20 have a
closed localization theorem but remain above the quadratic budget, while
P10--P16 require stronger direct low-mode treatment.

## Nested block theorem

Let the known source field have maximum degree `F=60`.  For one perturbation
degree `l`, choose the largest even `J` satisfying

```text
2 J < l.
```

The Gaunt triangle rule then gives

```text
P_J V_l P_J = 0.                                     (1)
```

Choose `K=120` and build the known-source generator through degree
`K+F=180`.  Relative to

```text
P_J + Q_(J,K) + Q_>K,
```

the finite high block `Q_(J,K) G Q_(J,K)` is bounded by an outward-inflated
Gershgorin upper bound `a_J`.  Rotational diffusion gives

```text
Q_>K G Q_>K
 <= [-122*123/(2 l_p) + ||h_60||_infinity] Q_>K
 = d_K Q_>K.                                         (2)
```

Because multiplication by the degree-60 source field couples a mode of degree
at most `K` only through degree `K+F`, the finite matrix contains the complete
cross block.  If its induced-norm bound is `b_J`, then

```text
sup spec(Q_J G Q_J)
 <= 0.5 [a_J+d_K+sqrt((a_J-d_K)^2+4 b_J^2)].         (3)
```

The exact low/high coupling is likewise contained by degree `J+F<=K`.
Only after equations (1)-(3) are formed are the already derived unknown
source-tail uncertainty and the working operator ball added in norm.

This preserves the common L60 conditional gap on every row:

```text
Delta_ball = 0.467126545675327.
```

## Authoritative schedule

| l | J | E_l | high resolvent row | principal tail q | fourth projector | first kappa | second kappa |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 18 | 8 | 0.150352073 | 1.07962043 | 0.252159682 | 5753.98883 | 0.0829352724 | 0.988171554 |
| 20 | 8 | 0.135604908 | 1.07962043 | 0.252159682 | 5189.61337 | 0.0748006315 | 0.891247526 |
| 22 | 10 | 0.123497801 | 0.744943449 | 0.173991430 | 3147.96342 | 0.0460582767 | 0.560059750 |
| 24 | 10 | 0.113378910 | 0.744943449 | 0.173991430 | 2890.03252 | 0.0422844551 | 0.514170808 |
| 26 | 12 | 0.104794962 | 0.546262333 | 0.127586818 | 1916.98304 | 0.0282282629 | 0.348492546 |
| 28 | 12 | 0.0974209009 | 0.546262333 | 0.127586818 | 1782.09153 | 0.0262419371 | 0.323970323 |
| 30 | 14 | 0.0910174985 | 0.418228076 | 0.0976827183 | 1256.80297 | 0.0185651155 | 0.231734083 |
| 32 | 14 | 0.0854047556 | 0.418228076 | 0.0976827183 | 1179.30016 | 0.0174202673 | 0.217443821 |
| 34 | 16 | 0.0804446246 | 0.330723115 | 0.0772447731 | 869.838395 | 0.0128707145 | 0.161962105 |
| 36 | 16 | 0.0760294515 | 0.330723115 | 0.0772447731 | 822.097640 | 0.0121643101 | 0.153072875 |
| 38 | 18 | 0.0720740423 | 0.268200202 | 0.0626417170 | 627.553995 | 0.00929476739 | 0.117676519 |
| 40 | 18 | 0.0685100922 | 0.268200202 | 0.0626417170 | 596.522419 | 0.00883515549 | 0.111857597 |
| 42 | 20 | 0.0652821958 | 0.221941338 | 0.0518373453 | 467.913099 | 0.00693443246 | 0.0882032904 |
| 44 | 20 | 0.0623449378 | 0.221941338 | 0.0518373453 | 446.860170 | 0.00662242983 | 0.0842347379 |
| 46 | 22 | 0.0596607375 | 0.186737979 | 0.0436151335 | 358.351892 | 0.00531276118 | 0.0678223923 |
| 48 | 22 | 0.0571982281 | 0.186737979 | 0.0436151335 | 343.560843 | 0.00509347586 | 0.0650230089 |
| 50 | 24 | 0.0549310234 | 0.159317634 | 0.0372107481 | 280.612374 | 0.00416127741 | 0.0532762161 |
| 52 | 24 | 0.0528367661 | 0.159317634 | 0.0372107481 | 269.913966 | 0.00400262780 | 0.0512450488 |
| 54 | 26 | 0.0508963874 | 0.137538061 | 0.0321238397 | 223.897552 | 0.00332080921 | 0.0426149210 |
| 56 | 26 | 0.0490935231 | 0.137538061 | 0.0321238397 | 215.966598 | 0.00320317869 | 0.0411054049 |
| 58 | 28 | 0.0474140507 | 0.119948139 | 0.0280154800 | 181.535331 | 0.00269282574 | 0.0346220204 |
| 60 | 28 | 0.0458457179 | 0.119948139 | 0.0280154800 | 175.530617 | 0.00260375411 | 0.0334768145 |

The direction norm `E_l` is the operator-norm embedding of one unit
interaction-energy coordinate at degree `l`.  The final three columns use one
`E_l` insertion and otherwise the complete interaction embedding
`E_full=2.02922674793`.

The finite-rank projector pairing described in the continuum-high
localization theorem also gives third- and fourth-principal bounds on every
row.  The largest values occur at P18:

```text
maximum third-principal bound  = 51.5615881605
generic P18 bound              = 90.7928101840
maximum fourth-principal bound = 2687.84092438
generic P18 bound              = 4732.91532628.
```

At P60 the corresponding localized bounds are `1.57293273303` and
`81.9950106651`.  Every row is strictly below its generic Riesz bound.

## Verification

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python -m pytest -q \
  tests/test_chapter6_wlc_high_resolvent.py \
  tests/test_check_chapter6_wlc_finite_high_localization.py

PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_finite_high_localization.py --mode full
```

The focused suite reports `20 passed`.  The authoritative checker covers all
22 even degrees from 18 through 60.

## Claim boundary

Established:

- the nested finite-high/diffusion-tail block theorem;
- full-sphere support separation for every P18--P60 direction;
- the fourth principal-projector channel on P18--P60;
- all principal-eigenvalue channels through fourth order on P18--P60;
- a positive correlated projector budget from P22 through P60.

Not established:

```text
fixed_mass_tensor_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

The direct projector-budget task is now concentrated on P10--P20.  P10--P16
also remain outside the closed principal schedule.  For P18--P60, the open
terms are now the reduced-multiplier derivatives, endpoint amplitudes, and
transverse-semigroup response rather than the principal derivatives.
