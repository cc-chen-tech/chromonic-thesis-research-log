# Onsager Kernel and Linear Nematic Channel

## Question

The previous Chapter 5 closure note reduced the Section 5.4 problem to a
finite residual system for `H(mu_i)` and `lambda_1`. Its first next step was:

```text
derive the azimuth-averaged kernel K(mu, mu') from
k(Omega, Omega') = |sin gamma|
```

This note records that derivation and fixes the normalization used by the
existing half-range ODF code.

## Full-Sphere Kernel

For two rod orientations `u` and `u'`,

```text
cos gamma = u dot u'
k(Omega, Omega') = |sin gamma| = sqrt(1 - (u dot u')^2)
```

Define the full-sphere operator:

```text
(K q)(u) = integral_{S^2} sqrt(1 - (u dot u')^2) q(u') dOmega'
```

The kernel depends only on `u dot u'`, so the operator is rotationally
invariant. Therefore its full-sphere eigenfunctions are spherical harmonics
`Y_lm`. Under an axisymmetric ansatz, this reduces to Legendre modes:

```text
q(mu) = P_l(mu),  mu = cos(theta)
```

The full-sphere eigenvalue is:

```text
Lambda_l = 2 pi integral_{-1}^{1} sqrt(1 - x^2) P_l(x) dx
```

Odd `l` modes vanish because the kernel is even. The first two even modes are:

```text
Lambda_0 = pi^2
Lambda_2 = -pi^2 / 8
```

The negative `P_2` eigenvalue is the analytic reason that increasing excluded
volume favors nematic alignment: a positive `P_2` perturbation lowers the
excluded-volume field relative to the isotropic mode.

## Half-Range Axisymmetric Kernel

The repository ODF implementation uses apolar symmetry:

```text
mu in [0, 1]
integral_0^1 f(mu) dmu = 1
```

The azimuth-averaged kernel used in that convention is:

```text
Kbar(mu, nu)
  = (1 / 2 pi) integral_0^{2 pi}
      sqrt(1 - c(mu, nu, phi)^2) dphi

c(mu, nu, phi)
  = mu nu + sqrt(1 - mu^2) sqrt(1 - nu^2) cos(phi)
```

Then:

```text
(Kbar f)(mu) = integral_0^1 Kbar(mu, nu) f(nu) dnu
```

This is the normalization already used by `src/chromonic/odf.py`. It implies:

```text
Kbar[1] = pi / 4
Kbar[P_2] = -pi / 32 P_2
```

These are the half-range versions of the full-sphere constants. The factor
change is expected because `Kbar` averages over azimuth and integrates over the
apolar half-range rather than integrating over the whole sphere.

## Self-Adjointness

The reduced kernel is symmetric in its two angular arguments:

```text
Kbar(mu, nu) = Kbar(nu, mu)
```

Therefore the continuous operator is self-adjoint under the half-range inner
product:

```text
<f, g> = integral_0^1 f(mu) g(mu) dmu
```

The existing quadrature code represents this as a weighted matrix action:

```text
K_ij = Kbar(mu_i, mu_j) w_j
```

so the symmetric object is not `K_ij` directly, but `Kbar(mu_i, mu_j)`. The
weighted action still satisfies:

```text
integral f(mu) (Kbar g)(mu) dmu
  = integral (Kbar f)(mu) g(mu) dmu
```

This matches the existing self-adjointness test.

## Linearization Around Isotropic State

For a one-species Onsager natural iteration with concentration-like scale `c`,
the fixed point has the schematic form:

```text
f(mu) proportional to exp[-2 c (Kbar f)(mu)]
```

Let:

```text
f(mu) = 1 + epsilon P_2(mu)
```

Using `Kbar[1] = pi/4` and `Kbar[P_2] = -pi/32 P_2`, the exponent becomes:

```text
-2 c Kbar[f]
  = constant + epsilon c pi/16 P_2(mu) + O(epsilon^2)
```

After normalization, the next iterate has `P_2` amplitude:

```text
epsilon_next = c pi / 16 * epsilon
```

Thus the isotropic fixed point loses linear stability in this simplified
one-species normalization when:

```text
c pi / 16 > 1
```

or:

```text
c > 16 / pi
```

This is not yet Lu's full Chapter 5 threshold. In the thesis problem, the same
`P_2` channel is length-weighted, and `lambda_1` also shifts with the aggregate
length distribution. The role of this calculation is narrower: it identifies
the correct angular channel and fixes the normalization of the kernel before
we linearize the coupled `H(mu), lambda_1` residual.

## Scratch Check Against Current Code

A direct numerical check with the current `onsager_kernel_matrix` gives:

```text
Kbar[P_2] coefficient = -0.0981748...
-pi / 32                  = -0.0981748...
```

The existing tests already check the two supporting invariants:

```text
Kbar[1] = pi / 4
weighted self-adjointness
```

## Next Theoretical Step

The next derivation should linearize the actual Chapter 5 finite residual:

```text
R_i = h_i - T_i(h, lambda_1)
R_lambda = -beta J + d rho H_excl^2 + log(sum_l A_l)
```

around the isotropic solution. The expected result is a scalar bifurcation
condition in the `P_2` channel, but with length moments and the `lambda_1`
constraint included.
