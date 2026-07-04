# Chapter 5 Onsager Kernel Action Baseline

## Question

The next piece of the Chapter 5.4 Onsager formulation is the operator action
that maps an orientation distribution function to the excluded-volume field:

```text
G(theta) = integral k(Omega, Omega') f(Omega') dOmega'
k(Omega, Omega') = |sin gamma|
```

The thesis leaves the eigenvalue/eigenfunction route unresolved. For the
numerical route, the first requirement is a stable discrete kernel action on the
axisymmetric ODF grid.

## Discretization

Use the existing half-range grid:

```text
mu = cos(theta) in [0, 1]
integral_0^1 f(mu) dmu = 1
```

For each pair `(mu, mu')`, average `|sin gamma|` over the azimuthal angle:

```text
cos gamma = mu mu' + sqrt(1 - mu^2) sqrt(1 - mu'^2) cos(phi)
K[f](mu) = integral_0^1 <|sin gamma|>_phi f(mu') dmu'
```

The matrix returned by `onsager_kernel_matrix` includes the `mu'` quadrature
weights, so applying it gives the discretized field.

## Checks

Command:

```bash
PYTHONPATH=src python3 scripts/check_chapter5_odf_basics.py
```

Output:

```text
case          onsager_field_mean  onsager_field_min  onsager_field_max
isotropic     0.785397761606      0.785397660212     0.785398044151
aligned_test  0.785397939209      0.388015663882     0.946978312415
```

The isotropic field is constant to quadrature tolerance and matches the analytic
isotropic average `pi/4`. The aligned test distribution produces an angle-
dependent field, as expected.

The automated tests also check weighted self-adjointness:

```text
integral f(mu) K[g](mu) dmu = integral K[f](mu) g(mu) dmu
```

## Interpretation

This is still not the full `H(theta)` self-consistency solve. It is the operator
action needed for that solve. The next layer can use this field in a natural
iteration update:

```text
f_l(mu) proportional to exp[-2 d rho l H(mu)]
```

and then verify that each update preserves ODF normalization and decreases the
discretized Onsager free energy.
