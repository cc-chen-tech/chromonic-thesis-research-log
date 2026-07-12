# Chapter 5 WLC Spherical Onsager-Maier-Saupe Bifurcation Design

## Objective

Lift the existing axisymmetric WLC-Onsager isotropic bifurcation to the full
apolar sphere and add the rotationally invariant Maier-Saupe interaction in
the same normalization. The result must identify every angular eigenfunction,
its degeneracy, and the exact annealed spinodal without fitting or angular
discretization.

This is a linear instability theory. It does not claim a nonlinear binodal or
identify the dense positional phase found in the finite-packing rigid limit.

## Full-sphere basis and Onsager operator

Use the isotropic probability measure

```text
dmu_0=dOmega/(4pi)
```

and normalized real spherical harmonics

```text
Psi_lm=sqrt(4pi)Y_lm,
integral dmu_0 Psi_lm Psi_l'm'=delta_ll'delta_mm'.
```

Apolarity restricts the physical sector to even `l`. By the Funk-Hecke
theorem, the Onsager operator is diagonal on the complete spherical basis:

```text
K[Psi_lm]=kappa_l Psi_lm,
kappa_l=1/2 integral_-1^1 sqrt(1-x^2)P_l(x)dx.     (1)
```

The eigenvalue is independent of `m`, so each degree has degeneracy `2l+1`.
The constants must agree with the existing axisymmetric convention:

```text
kappa_0=pi/4,
kappa_2=-pi/32,
kappa_4=-pi/256.
```

## WLC response in every spherical mode

For a chain of contour length `n`, persistence length `l_p`, and a field
coefficient `w_lm`, rotational diffusion gives

```text
a_l=l(l+1)/(2l_p),
f_n,lm=-chi_n(a_l)w_lm+O(w^2),
chi_n(a)=2n[an-1+exp(-an)]/(an)^2.                (2)
```

The response depends on `l` but not `m`. For the annealed isotropic geometric
distribution

```text
rho_n=q r^n,
q=exp(-beta J),
rho=sum_n n rho_n,
```

define the mode susceptibility density

```text
Xi_l=sum_n n rho_n chi_n(a_l).                    (3)
```

The existing closed infinite-support susceptibility supplies
`Xi_l=rho chi_bar_l(r,l_p)`.

## Unified rotationally invariant free energy

Let

```text
M_lm=sum_n n rho_n f_n,lm
```

be the segment-orientation moment. The angular quadratic interactions are

```text
F_Onsager=sum_lm d kappa_l |M_lm|^2,
F_MS=-U/10 sum_m=-2^2 |M_2m|^2.                  (4)
```

For an axisymmetric state, `M_20=sqrt(5) rho S`; therefore the second term in
(4) is exactly the existing Chapter 6 convention

```text
F_MS=-U(rho S)^2/2.
```

The self-consistent field is

```text
w_lm=[2d kappa_l-(U/5)delta_l2]M_lm.              (5)
```

Combining (2), (3), and (5) gives the complete isotropic residual spectrum

```text
R_lm=lambda_l w_lm,
lambda_l=1-g_l,
g_l=[-2d kappa_l+(U/5)delta_l2]Xi_l.              (6)
```

Every `m` in one degree has the same residual eigenvalue. The first nematic
instability is the five-dimensional `l=2` subspace, not a uniquely selected
uniaxial direction. A director or biaxial combination is selected only by
nonlinear terms or external symmetry breaking.

## Closed unified spinodal

Since `kappa_2=-pi/32`, the infinite-support spinodal is

```text
[pi d/16+U/5] rho chi_bar_2(r(rho),l_p)=1.        (7)
```

Define the equivalent Onsager scale

```text
d_eff=d+16U/(5pi).                                (8)
```

Equation (7) is exactly the existing WLC-Onsager scalar equation evaluated at
`d_eff`. This relation is restricted to the isotropic `l=2` Hessian; it does
not make the nonlinear Onsager and Maier-Saupe functionals equivalent.

The rigid endpoint satisfies

```text
[pi d/16+U/5]rho_0 sqrt(1+4rho_0/q)=1.            (9)
```

The high-stiffness correction remains

```text
rho_c(l_p)=rho_0[1+(2m_0-1)/l_p+O(l_p^-2)].       (10)
```

Mean-field attraction lowers `rho_0` through (9); flexibility raises the
threshold through (10). Their competition is explicit and parameter-free
once `d`, `U`, `J`, and `l_p` are specified.

## Implementation

Add one focused module rather than changing the existing validated
axisymmetric implementation:

```text
src/chromonic/chapter5_wlc_spherical_bifurcation.py
```

It will expose:

1. a finite-cutoff full spherical spectrum with `(l,m)` labels;
2. the equivalent scale `d_eff`;
3. the exact infinite-support unified spinodal;
4. rigid and first high-stiffness endpoints.

The implementation will reuse the existing geometric mass balance,
`onsager_legendre_eigenvalue`, and WLC susceptibility functions. It will not
duplicate the propagator or introduce a spherical angular grid.

## Verification gates

1. Mode multiplicities are exactly `2l+1` and all members of one degree have
   identical `kappa_l`, `Xi_l`, gain, and residual eigenvalue.
2. `U=0` reproduces the existing finite and infinite WLC-Onsager results.
3. `d=0`, `U>0` gives a finite pure Maier-Saupe spinodal.
4. The unified root is identical to the existing Onsager root evaluated at
   `d_eff`.
5. Central differentiation of the existing Chapter 6 axisymmetric phase
   residual reproduces the `l=2` eigenvalue, including the `U/5` factor.
6. The rigid root satisfies (9).
7. The high-stiffness approximation has an `O(l_p^-2)` remainder.
8. Invalid negative couplings, odd/duplicate degrees, and the null interaction
   `d=U=0` are rejected.

## Claim boundary

Established by this work:

- the full `Y_lm` eigenfunctions and degeneracies of the isotropic operator;
- the rotationally invariant WLC susceptibility in every apolar mode;
- the unified Onsager-Maier-Saupe isotropic Hessian;
- an exact scalar annealed spinodal and controlled rigid expansion.

Not established:

- nonlinear selection among uniaxial and biaxial `l=2` combinations;
- first-order I-N coexistence under the combined interaction;
- finite-wavevector columnar, smectic, or crystalline instability;
- quantitative material parameters.
