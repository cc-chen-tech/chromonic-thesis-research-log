# Chapter 5 Derivative-Consistent Cloud-Shadow Functional

## Question

The earlier Chapter 5 parent-binodal scaffold enforced length-resolved
chemical-potential, pressure, and lever-rule residuals, but it held the ODF
and internal length factors fixed while varying the explicit phase densities.
It was therefore a fixed-ODF diagnostic rather than a common tangent of one
joint functional `F[rho_l, f_l]`.

This pass asks whether the pure Onsager Chapter 5 model can produce a
nontrivial cloud-shadow pair and length fractionation when the ODF is
re-minimized for every trial length distribution.

## Phase Functional

For normalized apolar half-range ODFs `f_l(mu)`, use

```text
beta f =
    sum_l rho_l [log rho_l - 1 + beta J]
  + sum_l rho_l integral f_l log f_l dmu
  + d sum_l,m rho_l rho_m l m b_lm,

b_lm = integral integral f_l(mu) K(mu,nu) f_m(nu) dmu dnu.
```

Define

```text
rho_mol = sum_l l rho_l,
w_l = l rho_l / rho_mol,
H(mu) = sum_l w_l K[f_l](mu).
```

The excluded-volume term becomes

```text
beta f_ex = d rho_mol^2 sum_l w_l integral f_l H dmu.
```

The derivatives from the same functional are

```text
beta mu_l =
    log rho_l + beta J
  + integral f_l log f_l dmu
  + 2 d l rho_mol integral f_l H dmu,

beta Pi = sum_l rho_l beta mu_l - beta f
        = sum_l rho_l + beta f_ex.
```

ODF variation gives

```text
f_l(mu) proportional to exp[-2 d rho_mol l H(mu)],
```

which is the Chapter 5 thesis equation.

## Derivative Verification

`src/chromonic/chapter5_binodal.py` evaluates the functional, every
length-resolved chemical potential, pressure, and the ODF stationarity
residual. The tests check:

```text
uniform ODF angular average -> pi/4,
finite-difference d f / d rho_l -> analytic mu_l,
sum rho_l mu_l - f -> analytic pressure,
natural iteration -> stationary length-dependent ODF.
```

For a three-length high-density test, natural iteration gives

```text
S_l = 0.7910, 0.9327, 0.9615,
max ODF residual = 4.15e-09.
```

## Balanced Cloud-Shadow Equations

For a normalized parent shape `p_l^0`, the isotropic cloud is

```text
rho_l^I = rho_cloud p_l^0,
f_l^I = 1.
```

The shadow densities and ODFs are unknown. At every trial shadow density
vector, the nematic ODF is minimized first. The cloud density is then removed
exactly with the monotone isotropic pressure equation

```text
Pi_I(rho_cloud) = Pi_N.
```

The remaining root contains one equation per retained length:

```text
mu_l^I - mu_l^N = 0.
```

The nematic branch is first-order and non-monotone in density, so the
monodisperse solver uses a branch-aware density scan followed by bisection.
For multiple lengths, parent-composition continuation keeps Newton on the
same ordered branch.

## Monodisperse Check

The pure one-length Onsager root is

```text
rho_cloud = 4.18916281590,
rho_shadow = 5.33674477185,
S_shadow = 0.792358634903,
mu residual = -2.88e-07,
pressure residual = 7.11e-15,
ODF residual = 3.56e-08.
```

This is a nontrivial I-cloud/N-shadow pair and fixes the concentration
normalization of the new functional.

## Three-Length Fractionation

Continue the parent composition from

```text
(0.98, 0.015, 0.005)
```

to

```text
p_l^0 = (0.6, 0.3, 0.1),  l = 1,2,3.
```

At the target parent, the low-resolution reproducible root is

```text
rho_cloud = 1.40802067422,
rho_shadow = 1.57498090395,

p_l^cloud = (0.6, 0.3, 0.1),
p_l^shadow = (0.223373840646,
              0.309354145169,
              0.467272014185),

shadow/cloud enrichment =
  (0.372289734410,
   1.03118048390,
   4.67272014185),

mean length cloud = 1.5,
mean length shadow = 2.24389817354,
fractionation ratio = 1.49593211569.
```

The target residuals are

```text
mu_l^I - mu_l^N =
  (2.86e-05, 4.87e-05, 6.22e-05),

Pi_I - Pi_N = 0,
max ODF residual = 2.48e-06.
```

The nematic order parameters increase with length:

```text
S_l^N = (0.7252, 0.9172, 0.9548).
```

This directly resolves the mechanism of the Chapter 5 length-fractionation
trend within the truncated pure Onsager model: longer aggregates gain more
excluded-volume free energy by entering the aligned shadow, so the nematic
phase is both longer on average and more strongly ordered at large `l`.

## Reproduction

```text
PYTHONPATH=src:. python scripts/check_chapter5_cloud_shadow_functional.py
PYTHONPATH=src:. pytest -q tests/test_chapter5_binodal.py
```

Current verification:

```text
6 passed
check=passed
```

## Remaining Work

This is a cloud-shadow boundary result, not yet the full finite-volume-fraction
binodal. Before a final phase diagram claim, the calculation still needs:

1. length-cutoff refinement beyond `L = 3`;
2. angular-grid and azimuthal refinement beyond the diagnostic grids;
3. continuation from the cloud point into an interior lever-rule binodal;
4. stacking-energy and parent-law scans;
5. later addition of Maier-Saupe and solvent/counterion/crowding terms through
   the same derivative-consistent free energy.
