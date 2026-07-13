# Chapter 6 Full-Sphere Annealed WLC Design

## Objective

Replace the rigid aggregate orientation law in the Chapter 6 full-`S^2`
annealed closure by a wormlike-chain transfer operator, while retaining exact
infinite aggregate-length summation. The construction must reduce exactly to
the existing axisymmetric WLC Galerkin theory and approach the full-sphere
rigid population as persistence length and angular cutoff increase.

This stage closes one homogeneous semiflexible phase. Coexistence continuation
is added only after the single-phase spectrum, thermodynamic ledger, and both
limits pass.

## Alternatives

1. **Finite `Lmax` with one ODF per chain length.** Rejected because it restores
   the tail-cutoff ambiguity already removed in Chapter 5.
2. **A direction-grid Markov matrix for bending.** Useful as an independent
   numerical check, but rejected as the primary theory because rotational
   diffusion eigenvalues and modal degeneracies become grid dependent.
3. **Real spherical-harmonic Galerkin transfer operator.** Selected. The
   Laplace-Beltrami spectrum remains analytic, the full `(l,m)` degeneracy is
   explicit, and the annealed length sum is a finite-matrix resolvent.

## Normalized Real Spherical Harmonics

Use `dmu_0=dOmega/(4 pi)` and real harmonics `Y_lm` normalized by

```text
int Y_lm(u) Y_l'm'(u) dmu_0 = delta_ll' delta_mm',
Y_00=1.
```

Only even degrees `l=0,2,...,L` are retained, with every order
`m=-l,...,l`. This is the complete apolar subspace. For `m=0`,

```text
Y_l0(mu)=sqrt(2l+1) P_l(mu),
```

so the axisymmetric block has exactly the convention used by
`even_legendre_wlc_basis`.

Define the real Gaunt multiplication matrices

```text
G_c,ab = int Y_c Y_a Y_b dmu_0.                    (1)
```

The quadrature must close the Gram matrix and `G_0=I` within a reported
angular error. No claim of exact continuous-`S^2` integration is made at a
finite quadrature.

## WLC Transfer Operator

For a nonconstant apolar field

```text
h(u)=sum_(c>0) h_c Y_c(u),
```

the finite-modal WLC generator is

```text
A_ab = -l_a(l_a+1)/(2 l_p) delta_ab
       -sum_(c>0) h_c G_c,ab.                     (2)
```

If `A=U diag(epsilon_i) U^T` and `p_i=U_0i`, then the partition factor of an
aggregate of integer length `n` is

```text
Q_n=<0|exp(nA)|0>=sum_i p_i^2 exp(n epsilon_i).    (3)
```

The segment harmonic coefficient is the field derivative

```text
s_n,c=-(1/n) partial log Q_n / partial h_c.        (4)
```

Equations (2)-(4) are the full-sphere equivalent of the existing even-Legendre
propagator. With only `m=0` fields, the initial constant vector remains in the
`m=0` block and the two propagators must agree mode by mode.

## Exact Annealed Infinite-Length Sum

Let `lambda_e` include every orientation-independent per-segment field and let
`a` be the aggregate activity. For each transfer eigenvalue define

```text
x_i=epsilon_i-lambda_e.
```

Normalizability of the finite-modal chain ensemble requires

```text
max_i x_i < 0.                                     (5)
```

For all integer lengths `n>=1`, define

```text
C(x)=sum_n exp(nx)=exp(x)/(1-exp(x)),
S(x)=sum_n n exp(nx)=exp(x)/(1-exp(x))^2,
T(x)=sum_n n^2 exp(nx)=exp(x)(1+exp(x))/(1-exp(x))^3.
```

Then

```text
N=a sum_i p_i^2 C(x_i),
M=a sum_i p_i^2 S(x_i),
K_2=a sum_i p_i^2 T(x_i).                          (6)
```

The molecular harmonic densities are

```text
M_c=a sum_ij p_i p_j Gtilde_c,ij C[x_i,x_j],       (7)
```

where `C[x_i,x_j]` is the divided difference of `C`, with diagonal value
`S(x_i)`. Equation (7) is the exact all-length response; production code never
enumerates aggregate lengths.

At fixed target `M`, choose `a=M/M_raw`. The returned population must expose
`N`, `M`, `K_2`, `M_c/M`, the dominant tail exponent, and floating-point
representability of every moment.

## Unified Spherocylinder Thermodynamics

Write the orientation-independent and angular second-virial coefficients as

```text
b=pi D^2,
c=2 pi D^3/3,
g=D.
```

Keeping `(b,c,g)` explicit also permits the Chapter 5 zero-end-cap reference
`b=c=0`, `g=excluded_volume_scale`.

At fixed molecular density, the aggregate mass-action residual is

```text
R_a=log a+beta J+bM+2cN.                           (8)
```

Let `k_l` be the Onsager eigenvalue of `|u x v|` under `dmu_0`. For every
nonconstant mode,

```text
R_h,c = h_c-2gM k_l s_c
        +1_(l=2) U M s_c/5.                        (9)
```

The physical monomer multiplier is

```text
lambda=lambda_e-bN-2gM k_0.                       (10)
```

The free-energy ledger is

```text
f_id+stack=N(log a-1+beta J)-lambda_e M
           -M sum_(c>0) h_c s_c,
f_hard=bNM+cN^2+gM^2 sum_c k_l s_c^2,
f_MS=-U M^2 sum_(l=2,m) s_lm^2/10,
f=f_id+stack+f_hard+f_MS.                          (11)
```

At a stationary root,

```text
Pi=N+f_hard+f_MS=-lambda M-f.                      (12)
```

Equations (8)-(12) unify stacking, aggregate mixing, WLC bending and
orientation entropy, finite-spherocylinder exclusion, and Maier-Saupe
attraction in one derivative-consistent homogeneous functional.

## Solver And Semantics

Unknowns are every nonconstant `h_c` and `lambda_e`. Equation (6) enforces the
target molecular mass by construction; equations (8) and (9) provide the same
number of residuals. A damped finite-difference Newton method is acceptable for
the first closed solver because every residual evaluation is an exact finite
matrix calculation.

Return `stationary=True` only when field, activity, pressure identity, tail,
and representability gates pass. A stationary root is not called a global
minimum. Ordered character is measured by the rotationally invariant

```text
S_2=sqrt(sum_(m=-2)^2 s_2m^2/5).                   (13)
```

## Interfaces

Create `src/chromonic/chapter6_spherical_wlc.py` with:

```text
chapter6_real_apolar_wlc_basis(...)
evaluate_chapter6_spherical_wlc_propagator(...)
evaluate_chapter6_spherical_wlc_population(...)
chapter6_spherical_wlc_geometry(...)
evaluate_chapter6_spherical_wlc_phase_residual(...)
evaluate_chapter6_spherical_wlc_isotropic_state(...)
solve_chapter6_spherical_wlc_phase(...)
```

The new module may reuse public sphere quadrature and Onsager eigenvalues, but
must not modify the dirty Chapter 5 residual files.

## Verification Gates

1. Real harmonics are orthonormal, apolar, and reproduce the known real `Y_22`.
2. `G_0=I`; triple products agree with direct quadrature.
3. With only `m=0` fields, generator, partition factors, and segment modes match
   `chapter5_wlc.py`.
4. Equations (6)-(7) match an explicit long sum over integer lengths.
5. Nonnegative spectral tail exponents and unrepresentable moments are rejected.
6. The isotropic spherocylinder state matches
   `chapter6_spherical_annealed.py` for every persistence length.
7. A rotated `l=2` seed yields the same scalar thermodynamics within angular
   and modal cutoff error.
8. Increasing persistence length and harmonic cutoff moves a smooth ordered
   population toward the rigid full-sphere geometric population.
9. At a stationary root, equations (8), (9), and (12) close.
10. Existing Chapter 5 WLC and Chapter 6 rigid full-sphere tests remain green.

## Claim Boundary

Passing these gates closes the finite-real-harmonic, exact-infinite-length,
homogeneous annealed WLC equations on full `S^2`. It does not prove the
continuous angular/modal limit, a global free-energy minimum, a full I-N
binodal, or solvent/salt/counterion/crowding mechanisms. Those remain later
requirements of the full thesis objective.
