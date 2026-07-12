# Chapter 5 Spherical WLC Cubic Symmetry Selection

## Result in one sentence

The exact WLC cubic invariant lifts from the axisymmetric `P2` calculation to
the full five-dimensional `l=2` space as a positive coefficient multiplying
`Tr(A^3)`; at fixed amplitude it strictly orders the candidate symmetries as

```text
prolate uniaxial < maximally biaxial < oblate uniaxial.
```

Therefore the ordinary annealed WLC isotropic spinodal generically selects a
prolate-uniaxial branch at leading nonlinear order, for pure Onsager, mixed
Onsager-Maier-Saupe, and pure Maier-Saupe interactions.

## Tensor form of the five-dimensional mode

Every real `l=2` angular field can be represented by a symmetric traceless
matrix `A`:

```text
w(u)=u_i A_ij u_j.
```

Isotropic fourth- and sixth-rank tensor averages give

```text
<w^2>_0=2Tr(A^2)/15,                              (1)
<w^3>_0=8Tr(A^3)/105.                             (2)
```

For a uniaxial normalized field `w_2 sqrt(5)P2(u.n)`, the corresponding
matrix is

```text
A=(3sqrt(5)w_2/2)(nn-I/3).                        (3)
```

Substitution yields

```text
<w^2>_0=w_2^2,
<w^3>_0=(2sqrt(5)/7)w_2^3.                        (4)
```

Thus the previously verified axisymmetric Gaunt coefficient

```text
T_222=2sqrt(5)/7
```

is not a special uniaxial assumption. It is the uniaxial section through the
unique rotational cubic invariant `Tr(A^3)`.

## Exact WLC partition invariant

For a chain of contour length `n`, persistence length `l_p`, and
`a=3/l_p`, the exact isotropic propagator expansion is

```text
log Q_n(A)
 =I_n [2Tr(A^2)/15]
  -J_n [8Tr(A^3)/105]+O(A^4),                     (5)

J_n=[an-2+(an+2)exp(-an)]/a^3 > 0.
```

No rigid-chain or Gaussian-ODF replacement is used. `J_n` is the same
third-order time-ordered WLC return integral already checked against the
matrix-exponential propagator.

For the annealed isotropic distribution `rho_n=q r^n`, define

```text
Jbar=sum_n rho_n J_n > 0.
```

At the unified spinodal,

```text
C_2=pi d/16+U/5,
C_2 Xi_2=1.
```

The quadratic term in the uniaxial residual is

```text
R_2=(1-g_2)w_2+B w_2^2+O(w_2^3),
B=3 C_2 T_222 Jbar.                               (6)
```

Every factor in equation (6) is positive. Hence `B>0` for every finite
`l_p` whenever `d>=0`, `U>=0`, and at least one interaction is nonzero.

Equation (6) is also exactly the existing pure-Onsager cubic coefficient
evaluated at

```text
d_eff=d+16U/(5pi).
```

This effective-scale equivalence is valid through the cubic invariant in the
pure `l=2` subspace. It need not survive quartic stable-mode elimination,
because Onsager acts on induced `l=4` modes whereas Maier-Saupe does not.

## Cubic tensor potential

The reduced potential whose uniaxial derivative gives equation (6) is

```text
Phi_3(A)=[4B/(45sqrt(5))]Tr(A^3).                 (7)
```

Indeed, equation (3) gives

```text
Phi_3=B w_2^3/3.
```

The field sign has direct physical meaning. Negative `w_2` lowers the
orientational energy along the director and produces positive prolate order.

## Why biaxial order loses at ordinary onset

For every real symmetric traceless `3x3` matrix,

```text
6[Tr(A^3)]^2 <= [Tr(A^2)]^3.                     (8)
```

Equality holds exactly when two eigenvalues coincide, which is the uniaxial
boundary. A maximally biaxial tensor has eigenvalues `(a,0,-a)` and
`Tr(A^3)=0`.

At fixed `Tr(A^2)`, equation (7) with `B>0` is minimized by the most negative
allowed cubic invariant. This is the negative-field prolate-uniaxial state.
The maximally biaxial state receives no cubic gain, while oblate uniaxial has
the opposite sign and the largest cubic cost.

This is a local nonlinear selection theorem. It does not rule out a separate
biaxial phase far from the spinodal or under interactions that tune the cubic
coefficient to zero.

## Independent tensor checks

The implementation validates equations (1) and (2) by direct sphere
quadrature on a generic rotated tensor. It also checks equation (8) on 100
deterministic random symmetric traceless matrices.

For normalized uniaxial fields with `|w_2|=0.2`, the three fixed-norm tensors
have

| symmetry | `Tr(A^2)` | `Tr(A^3)` | biaxiality |
|---|---:|---:|---:|
| prolate uniaxial | 0.3 | -0.0670820 | 0 |
| maximally biaxial | 0.3 | 0 | 1 |
| oblate uniaxial | 0.3 | 0.0670820 | 0 |

The tiny negative equality margins for the two uniaxial rows are floating-
point roundoff at `3.1e-17`; the analytic margin is zero.

## Unified coefficient table

The authoritative command is

```bash
PYTHONPATH=src:. python \
  scripts/check_chapter5_wlc_spherical_subcritical.py
```

For `beta=1`, `J=0.3`, and `d=0.7`:

| `U` | `l_p` | `rho_c` | Onsager gain fraction | MS gain fraction | `Jbar` | `B` |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3 | 4.974706 | 1.000000 | 0 | 2.631715 | 0.693274 |
| 0 | 10 | 2.862954 | 1.000000 | 0 | 4.531477 | 1.193729 |
| 0 | 100 | 2.153635 | 1.000000 | 0 | 5.983128 | 1.576139 |
| 0.1 | 10 | 2.576506 | 0.872971 | 0.127029 | 3.829392 | 1.155569 |
| 0.4 | 10 | 2.007323 | 0.632090 | 0.367910 | 2.562320 | 1.067875 |
| 1.0 | 10 | 1.431013 | 0.407310 | 0.592690 | 1.477816 | 0.955787 |

All twelve tested `(U,l_p)` combinations have `B>0` and the same symmetry
ordering. The pure Maier-Saupe control `d=0`, `U=0.4`, `l_p=10` gives

```text
B=1.35237803094,
Onsager gain fraction=0,
MS gain fraction=1,
selection=prolate_uniaxial.
```

Thus prolate selection is not caused specifically by hard-core Onsager
repulsion. It follows from the apolar `l=2` WLC orientational statistics and
persists when the linear ordering field is entirely Maier-Saupe.

## Cubic potential values

For the reference amplitude `|w_2|=0.2` and mixed `U=0.4`, `l_p=10`,

```text
Phi_prolate = -0.00284766586420,
Phi_biaxial =  0,
Phi_oblate  = +0.00284766586420.
```

The reproduction script checks the strict ordering for every table row and
terminates with `check=passed` only when the effective-scale coefficient and
symmetry verdict both close.

## Consequences

The linear fivefold degeneracy is now resolved at the first nonlinear order:

1. the isotropic Hessian makes all `Y_2m` combinations equivalent;
2. the WLC cubic invariant favors the extremal negative `Tr(A^3)`;
3. the extremum is necessarily prolate uniaxial;
4. together with the previously established positive gain-density derivative
   and the present field-sign convention, the nonzero positive cubic term
   makes the prolate branch subcritical, so the spinodal is not the binodal.

This explains why an arbitrary-orientation treatment can legitimately use a
uniaxial branch near the ordinary transition, while also showing exactly what
would be required for biaxial onset: a tuned vanishing cubic invariant or an
additional interaction with a competing cubic symmetry.

## Claim boundary

Established:

- the complete tensor form of the exact WLC cubic invariant;
- the positivity of the unified cubic residual coefficient;
- prolate-uniaxial selection over the full `l=2` subspace at ordinary onset;
- exclusion of leading-order biaxial selection at nonzero cubic coefficient;
- consistency with pure Onsager, mixed, and pure Maier-Saupe limits.

Not established:

- quartic stability and global phase selection far from the spinodal;
- a tuned cubic-zero biaxial critical endpoint;
- first-order binodal locations under the unified interaction;
- finite-wavevector smectic, columnar, or crystalline competition.
