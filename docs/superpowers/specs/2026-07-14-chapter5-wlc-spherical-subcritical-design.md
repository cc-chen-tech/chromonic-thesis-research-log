# Chapter 5 WLC Spherical Subcritical Selection Design

## Objective

Lift the exact axisymmetric WLC cubic invariant into the complete five-
dimensional `l=2` subspace and determine whether the first nonlinear state
selected from the isotropic spinodal is uniaxial or biaxial when Onsager and
Maier-Saupe interactions are both present.

The calculation must reuse the exact WLC third-order time integral. It must
not replace the chain by a rigid-rod entropy expansion or fit a Landau
polynomial to nonlinear roots.

## Tensor representation

Represent an arbitrary real `l=2` field by a symmetric traceless matrix `A`:

```text
w(u)=u_i A_ij u_j.
```

Under the isotropic measure `dOmega/(4pi)`, rotational invariance gives

```text
<w^2>_0=2 Tr(A^2)/15,                             (1)
<w^3>_0=8 Tr(A^3)/105.                            (2)
```

For a uniaxial normalized `P2` field `w_2 sqrt(5)P2(u.n)`, use

```text
A=(3sqrt(5)w_2/2)(nn-I/3).                        (3)
```

Equations (1)-(3) recover

```text
<w^2>_0=w_2^2,
<w^3>_0=(2sqrt(5)/7)w_2^3.
```

Thus the existing axisymmetric Gaunt coefficient is one section through the
unique rotational cubic invariant `Tr(A^3)`.

## Exact WLC cubic functional

For contour length `n`, the isotropic WLC partition expansion is

```text
log Q_n(A)
 =I_n [2Tr(A^2)/15]
  -J_n [8Tr(A^3)/105]+O(A^4),                     (4)
```

where `I_n` is the existing second-order return integral and

```text
J_n=[a n-2+(a n+2)exp(-a n)]/a^3,
a=3/l_p.
```

At the unified spinodal define

```text
C_2=pi d/16+U/5,
Xi_2=sum_n n rho_n chi_n,
C_2 Xi_2=1.
```

The coefficient of the quadratic term in the uniaxial residual is

```text
B=3 C_2 T_222 sum_n rho_n J_n,
T_222=2sqrt(5)/7.                                 (5)
```

Equation (5) equals the existing pure-Onsager result at the effective scale
`d_eff=d+16U/(5pi)`. Since every factor is positive, `B>0` for every finite
`l_p`, `d>=0`, `U>=0` with a nonzero angular interaction.

The cubic reduced potential matching the uniaxial residual is

```text
Phi_3(A)=[4B/(45sqrt(5))]Tr(A^3).                 (6)
```

## Symmetry selection

For every real symmetric traceless `3x3` matrix,

```text
6[Tr(A^3)]^2 <= [Tr(A^2)]^3.                     (7)
```

Equality holds exactly when two eigenvalues coincide, i.e. for a uniaxial
tensor. A maximally biaxial tensor has eigenvalues `(a,0,-a)` and
`Tr(A^3)=0`.

At fixed `Tr(A^2)`, equation (6) with `B>0` is minimized by the most negative
allowed `Tr(A^3)`. Through equation (3), this is `w_2<0`, the prolate uniaxial
branch. Oblate uniaxial has the opposite cubic sign; maximal biaxial order has
zero cubic advantage.

Therefore the ordinary isotropic spinodal does not produce a stable biaxial
branch at leading nonlinear order. Biaxial selection would require the cubic
coefficient to vanish or additional symmetry-breaking interactions.

## Implementation

Add:

```text
src/chromonic/chapter5_wlc_spherical_subcritical.py
```

with:

1. validated tensor-invariant evaluation for symmetric traceless matrices;
2. construction of the normalized uniaxial field tensor;
3. exact unified cubic state obtained from the existing subcritical solution
   at `d_eff`;
4. explicit symmetry-selection and biaxiality diagnostics.

The module must not alter the existing scalar subcritical or nonlinear WLC
solvers.

## Verification gates

1. Isotropic sphere quadrature reproduces equations (1) and (2) for generic
   rotated traceless tensors.
2. The uniaxial constructor reproduces the normalized `sqrt(5)P2` field and
   `T_222=2sqrt(5)/7`.
3. Random traceless symmetric tensors satisfy equation (7); equality is
   reached for uniaxial tensors and `Tr(A^3)=0` for `(a,0,-a)`.
4. `U=0` reproduces the existing pure-Onsager spinodal and cubic residual
   coefficient.
5. Mixed and pure-Maier-Saupe cases have `B>0` and select
   `prolate_uniaxial`.
6. Equation (5) agrees with the existing scalar subcritical solver evaluated
   at `d_eff`.
7. The tensor cubic potential along equation (3) equals `B w_2^3/3`.
8. Negative couplings, null interaction, nonsymmetric tensors, and nonzero
   traces are rejected.

## Claim boundary

Established by this stage:

- nonlinear lifting of the exact WLC cubic invariant to the full `l=2`
  tensor subspace;
- generic prolate-uniaxial selection and exclusion of leading-order biaxial
  selection at the ordinary spinodal;
- persistence of this selection under the unified Onsager-Maier-Saupe
  interaction.

Not established:

- the quartic coefficient or global stability far from the spinodal;
- a biaxial critical endpoint with tuned zero cubic coefficient;
- first-order binodal endpoints;
- finite-wavevector positional order.
