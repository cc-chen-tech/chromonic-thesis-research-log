# Chapter 5 Onsager Legendre Spectrum

## Question

The thesis leaves the Chapter 5 angular operator `G_hat(theta)` unresolved. In
the axisymmetric apolar reduction used by the current code, the immediate
operator question is:

```text
What are the eigenfunctions and eigenvalues of the azimuth-averaged
Onsager kernel Kbar(mu, nu)?
```

## Operator

The half-range apolar kernel is:

```text
(Kbar f)(mu) = integral_0^1 Kbar(mu, nu) f(nu) dnu
```

where `Kbar(mu,nu)` is the azimuthal average of `|sin gamma|`. Because the
full kernel depends only on `u dot u'`, the full-sphere eigenfunctions are
spherical harmonics. In the uniaxial apolar reduction this becomes:

```text
eigenfunctions = even Legendre modes P_l(mu)
```

with half-range eigenvalues:

```text
lambda_l = 1/2 integral_{-1}^{1} sqrt(1 - x^2) P_l(x) dx
```

Odd modes vanish by apolar symmetry.

## Verified Spectrum

The new `onsager_legendre_eigenvalue(l)` function evaluates this integral from
the Legendre polynomial coefficients and exact even moments of
`sqrt(1 - x^2)`.

Current scan:

```text
degree  eigenvalue          max_numeric_residual
0       0.785398163397      5.23878480596e-08
2      -0.0981747704247     5.04225997205e-08
4      -0.0122718463031     5.04190345151e-08
6      -0.00383495196971    5.04134158304e-08
8      -0.00167779148675    5.04057124191e-08
```

The first constants are:

```text
lambda_0 = pi / 4
lambda_2 = -pi / 32
lambda_4 = -pi / 256
```

The numerical residual is:

```text
max_mu |Kbar[P_l](mu) - lambda_l P_l(mu)|
```

computed using the same quadrature kernel matrix as the Chapter 5 ODF solver.

## Interpretation

This closes the operator-spectrum part of the Chapter 5 question in the
linear/isotropic setting:

```text
G_hat angular eigenbasis: Legendre modes P_l
nematic instability channel: P_2
P_2 eigenvalue: -pi / 32 in current half-range normalization
```

The negative `P_2` eigenvalue is why the excluded-volume operator amplifies a
nematic perturbation in the natural-iteration exponent. Higher even modes are
also eigenfunctions, but their eigenvalues are smaller in magnitude on this
branch.

## Boundary

This does not solve the nonlinear Chapter 5 self-consistent equations by
itself. It supplies the angular spectral basis and normalization needed for the
next closure step: represent `H(mu)` in even Legendre modes, couple those mode
amplitudes to the length distribution and `lambda_1`, and solve the finite
self-consistent residual.
