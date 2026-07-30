# Chapter 5 Spherical WLC Onsager-Maier-Saupe Bifurcation

## Result in one sentence

The annealed WLC isotropic Hessian is exactly diagonal in the complete real
spherical-harmonic basis, and the unified Onsager-Maier-Saupe instability is a
fivefold-degenerate `Y_2m` mode governed by one scalar equation:

```text
[pi d/16+U/5] rho chi_bar_2(r(rho),l_p)=1.        (1)
```

Thus the axisymmetric `P2` calculation found the correct critical degree, but
the isotropic state does not linearly select a director or distinguish a
uniaxial from a biaxial combination. That selection begins beyond linear
order.

## Full-sphere eigenproblem

Use the isotropic measure and normalized real spherical harmonics

```text
dmu_0=dOmega/(4pi),
Psi_lm=sqrt(4pi)Y_lm,
integral dmu_0 Psi_lm Psi_l'm'=delta_ll'delta_mm'.
```

For the rotationally invariant Onsager kernel `|u x u'|`, the Funk-Hecke
theorem gives

```text
K[Psi_lm]=kappa_l Psi_lm,
kappa_l=1/2 integral_-1^1 sqrt(1-x^2)P_l(x)dx.    (2)
```

Apolarity retains even `l`. The first values are

```text
kappa_0= pi/4,
kappa_2=-pi/32,
kappa_4=-pi/256.
```

The eigenvalue is independent of `m`; therefore degree `l` has degeneracy
`2l+1`. The complete eigenfunctions sought in the thesis are not only the
axisymmetric Legendre functions `P_l`, but all rotations and non-axisymmetric
members `Y_lm` of each spherical multiplet.

## WLC response

The zero-field WLC generator is also rotationally invariant:

```text
A_0 Psi_lm=-a_l Psi_lm,
a_l=l(l+1)/(2l_p).
```

For a contour of length `n`, perturbation by `w_lm Psi_lm` gives

```text
f_n,lm=-chi_n(a_l)w_lm+O(w^2),
chi_n(a)=2n[an-1+exp(-an)]/(an)^2.                (3)
```

This response depends on `l` but not `m`. For the annealed geometric
distribution

```text
rho_n=q r^n,
q=exp(-beta J),
rho=sum_n n rho_n,
```

define

```text
Xi_l=sum_n n rho_n chi_n(a_l)
    =rho chi_bar_l(r,l_p).                         (4)
```

All chain-length, binding-energy, and flexibility dependence enters through
the scalar `Xi_l`.

## Unified free-energy normalization

Let

```text
M_lm=sum_n n rho_n f_n,lm.
```

The rotationally invariant quadratic angular interactions are

```text
F_Onsager=sum_lm d kappa_l |M_lm|^2,
F_MS=-U/10 sum_m=-2^2 |M_2m|^2.                  (5)
```

For an axisymmetric distribution,

```text
Psi_20=sqrt(5)P2,
M_20=sqrt(5)rho S,
```

so equation (5) gives exactly

```text
F_MS=-U(rho S)^2/2,
```

which is the convention already implemented in the Chapter 6 spherocylinder
free energy. The corresponding field is

```text
w_lm=[2d kappa_l-(U/5)delta_l2]M_lm.              (6)
```

Combining equations (3), (4), and (6) yields the full residual Hessian

```text
R_lm=lambda_l w_lm,
lambda_l=1-g_l,
g_l=[-2d kappa_l+(U/5)delta_l2]Xi_l.              (7)
```

At `l=2`, equation (7) reduces to equation (1).

## Exact effective-scale law

Define

```text
d_eff=d+16U/(5pi).                                (8)
```

The unified linear `l=2` equation is exactly the pure WLC-Onsager equation
evaluated at `d_eff`. This is an isotropic-Hessian equivalence, not a claim
that the nonlinear free energies are identical.

It produces a second exact law. At the spinodal,

```text
g_Onsager = [pi d/16]/[pi d/16+U/5],
g_MS      = [U/5]/[pi d/16+U/5].                 (9)
```

The two fractions sum to one and are independent of `J`, `l_p`, the mean
length, and the critical density. Annealed polymerization and flexibility
move the threshold through `Xi_2`; they do not change the linear gain split
between the two interactions.

## Rigid and high-stiffness laws

With `q=exp(-beta J)`, the rigid endpoint satisfies

```text
[pi d/16+U/5]rho_0 sqrt(1+4rho_0/q)=1.            (10)
```

If `m_0` is its isotropic mean length, the WLC correction is

```text
rho_c(l_p)=rho_0[1+(2m_0-1)/l_p+O(l_p^-2)].       (11)
```

Mean-field attraction lowers `rho_0` through equation (10). Finite
flexibility raises the threshold through equation (11). The functional form
of the first flexibility correction survives the unified interaction because
the effective coupling cancels when the rigid condition is differentiated.

## Reproduction

The authoritative command is

```bash
PYTHONPATH=src:. python \
  scripts/check_chapter5_wlc_spherical_bifurcation.py
```

For `beta=1`, `J=0.3`, `d=0.7`, `U=0.4`, `l_p=10`, and molecular density
`rho=2`, the degree spectrum is

| `l` | degeneracy | `kappa_l` | `Xi_l` | Onsager gain | MS gain | total gain |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 5 | -0.098175 | 4.577136 | 0.629103 | 0.366171 | 0.995274 |
| 4 | 9 | -0.012272 | 2.571148 | 0.044174 | 0 | 0.044174 |
| 6 | 13 | -0.003835 | 1.519941 | 0.008160 | 0 | 0.008160 |
| 8 | 17 | -0.001678 | 0.973666 | 0.002287 | 0 | 0.002287 |

The `l=2` subspace is already close to instability, whereas all higher even
degrees remain strongly stable. Every one of the five `m=-2,...,2` members
has exactly the same gain in the analytic spectrum.

The exact critical densities are

| `U` | `l_p=3` | `l_p=10` | `l_p=100` | rigid |
|---:|---:|---:|---:|---:|
| 0 | 4.974706 | 2.862954 | 2.153635 | 2.080265 |
| 0.1 | 4.410168 | 2.576506 | 1.959133 | 1.895107 |
| 0.4 | 3.318380 | 2.007323 | 1.563287 | 1.516965 |
| 1.0 | 2.261814 | 1.431013 | 1.147236 | 1.117415 |

Both trends are monotone: increasing `U` lowers the instability threshold;
increasing flexibility raises it. For `U=0.4`, equation (9) gives the same
gain partition at every persistence length:

```text
g_Onsager=0.632090329747,
g_MS=0.367909670253.
```

## Independent Chapter 6 derivative check

The existing Chapter 6 phase residual was not used to construct the new
module. At a low-density isotropic rigid-spherocylinder state, central
differentiation of its `P2` residual gives

```text
numerical Jacobian = 0.979844472542,
predicted Jacobian = 0.979844472542,
absolute error     = 4.37e-13.
```

The prediction includes both `pi D/16` and `U/5`. This independently fixes
the sign and normalization of the unified field.

## High-stiffness remainder

For `U=0.4`, the scaled remainder

```text
[rho_exact-rho_first_order]l_p^2/rho_0
```

is

```text
l_p=1000: 2.21846916,
l_p=2000: 2.21954844,
l_p=4000: 2.22008842.
```

Its convergence to a constant verifies the `O(l_p^-2)` remainder in equation
(11).

## Physical interpretation

Three distinctions are now explicit:

1. `G_hat` selects a degree `l`, not a unique director. At isotropy the first
   unstable eigenspace is the five-dimensional `Y_2m` multiplet.
2. Annealed length and WLC flexibility renormalize the common susceptibility
   `Xi_2`; Onsager and Maier-Saupe interactions add only in the `l=2` Hessian.
3. Linear theory cannot decide whether the emerging state is uniaxial,
   biaxial, or pre-empted by a first-order transition. Those questions require
   cubic/quartic invariants and coexistence thermodynamics.

The next controlled derivation is therefore the nonlinear invariant expansion
inside the five-dimensional `l=2` subspace. Only after that angular selection
is fixed should a finite-wavevector kernel be used to test whether the dense
branch is pre-empted by smectic or columnar order.

## Claim boundary

Established:

- all apolar even-`l` spherical-harmonic eigenmodes and their `2l+1`
  degeneracies in the uniform, zero-wavevector linear model;
- the WLC response in every apolar spherical degree;
- the unified Onsager-Maier-Saupe residual Hessian;
- the exact effective-scale and gain-partition laws;
- the scalar infinite-support spinodal and rigid expansion;
- agreement with the existing nonlinear Chapter 6 residual derivative.

Not established:

- nonlinear uniaxial-versus-biaxial selection;
- the first-order unified I-N binodal;
- finite-wavevector positional instability;
- material-specific values of `d`, `U`, `J`, or `l_p`.
