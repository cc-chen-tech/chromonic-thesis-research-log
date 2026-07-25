# Chapter 6 Arb localization of the finite P14--P60 sector

## Result

The nested finite-high theorem now uses an Arb enclosure of the complete
finite-block spectrum instead of a Gershgorin row-sum bound.  Every binary64
matrix entry is first enclosed by an Arb ball, and `arb_mat.eig()` encloses
all eigenvalues of the symmetric block.  The upper endpoint of the largest
real eigenvalue is then propagated through the finite-high/diffusion-tail
Schur bound.

This closes the projector and every principal response channel through fourth
order for all 24 even degrees from P14 through P60.  The sharper finite
spectrum also moves the positive correlated projector budget from P22 down to
P20:

```text
P20 fourth-projector bound = 4559.73593752
quadratic ceiling          = 4600.03220402.
```

P14--P18 have closed localized response channels but remain above that
separate budget.  The worst row is P14:

```text
P14 fourth-projector bound = 10319.5574129.
```

The P14/P16 second-principal channel initially failed by 2.1% because the
state response estimate replaced the low-sector norm by one.  For the
orthogonal decomposition `psi=p+q`, normalization instead gives

```text
||p|| = sqrt(1-||q||^2).
```

Retaining this identity changes the maximized response factor from `a+s q`
to

```text
max_{0<=x<=q} [a sqrt(1-x^2) + s x].
```

The certified P14/P16 localization ratio is then
`0.980595404202 < 1`, so both rows enter the closed schedule without changing
the operator ball or contour.

This result does not certify the complete fixed-mass tensor.

## Nested block theorem

Let the known source field have maximum degree `F=60`.  For one perturbation
degree `l`, choose the largest even `J` satisfying

```text
2 J < l.
```

The Gaunt triangle rule gives

```text
P_J V_l P_J = 0.                                     (1)
```

Choose `K=120` and build the known-source generator through degree
`K+F=180`.  Relative to

```text
P_J + Q_(J,K) + Q_>K,
```

the complete finite high block `Q_(J,K) G Q_(J,K)` is represented by a real
symmetric matrix.  Enclose every input entry exactly as a binary64 interval,
compute all Arb eigenvalue balls, and let `a_J` be the outward upper endpoint
of the largest eigenvalue.

Rotational diffusion gives

```text
Q_>K G Q_>K
 <= [-122*123/(2 l_p) + ||h_60||_infinity] Q_>K
 = d_K Q_>K.                                         (2)
```

Multiplication by the degree-60 source field couples a mode of degree at most
`K` only through degree `K+F`, so the finite matrix also contains the complete
cross block.  If its induced-norm bound is `b_J`, then

```text
sup spec(Q_J G Q_J)
 <= 0.5 [a_J+d_K+sqrt((a_J-d_K)^2+4 b_J^2)].         (3)
```

The exact low/high coupling is contained by degree `J+F<=K`.  Only after
equations (1)--(3) are formed are the already certified unknown source-tail
uncertainty and working operator ball added in norm.  This preserves the
common conditional gap

```text
Delta_ball = 0.467126545675327.
```

## Representative authoritative rows

| l | J | high resolvent row | principal tail q | fourth projector | first kappa | second kappa | third kappa | fourth kappa |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 14 | 6 | 1.45750591 | 0.340419850 | 10319.5574 | 0.145319743 | 1.63750839 | 92.4737231 | 4820.53921 |
| 16 | 6 | 1.45750591 | 0.340419850 | 9058.16244 | 0.127556812 | 1.43735011 | 81.1703420 | 4231.30813 |
| 18 | 8 | 0.960453606 | 0.224326688 | 5055.61162 | 0.0733028688 | 0.864162240 | 45.3034186 | 2361.61039 |
| 20 | 8 | 0.960453606 | 0.224326688 | 4559.73594 | 0.0661130147 | 0.779401567 | 40.8598685 | 2129.97370 |
| 22 | 10 | 0.682368542 | 0.159376230 | 2864.15065 | 0.0419989990 | 0.508643389 | 25.6657009 | 1337.92080 |
| 26 | 12 | 0.510195154 | 0.119162850 | 1783.32454 | 0.0262854424 | 0.323937087 | 15.9804004 | 833.038231 |
| 60 | 28 | 0.117795707 | 0.0275127509 | 172.338042 | 0.00255643166 | 0.0328677867 | 1.54432402 | 80.5036744 |

The maximum localized principal bounds occur at P14:

```text
first  = 0.145319743354
second = 1.63750839124
third  = 92.4737230758
fourth = 4820.5392072.
```

Every row is strictly below its corresponding generic Riesz bound.  The
projector budget is positive on P20--P60, while P14--P18 remain separate
finite-low budget tasks.

## Verification

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python -m pytest -q \
  tests/test_chapter6_wlc_high_resolvent.py \
  tests/test_check_chapter6_wlc_finite_high_localization.py \
  tests/test_chapter6_wlc_harmonic_localization.py \
  tests/test_check_chapter6_wlc_harmonic_localization.py

PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_finite_high_localization.py --mode full
```

The focused suite reports `41 passed`.  The authoritative checker reports:

```text
covered_degree_min=14
covered_degree_max=60
covered_degree_count=24
projector_budget_degree_min=20
projector_budget_degree_max=60
principal_third_channel_closed=1
principal_fourth_channel_closed=1
fixed_mass_tensor_certified=0
check=passed: P14--P60 localized response channels closed
```

## Claim boundary

Established:

- an Arb-certified spectral upper bound for a symmetric binary64 matrix;
- the nested finite-high/diffusion-tail block theorem with Arb finite spectrum;
- full-sphere support separation for every P14--P60 direction;
- all principal response channels through fourth order on P14--P60;
- a positive correlated projector budget from P20 through P60.

Not established:

```text
fixed_mass_tensor_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

P10 and P12 remain direct finite-low/fiber problems.  P14--P18 have closed
response theorems but not a positive correlated projector budget.
Reduced-multiplier derivatives, endpoint amplitudes, and transverse-semigroup
response remain outside this certificate.
