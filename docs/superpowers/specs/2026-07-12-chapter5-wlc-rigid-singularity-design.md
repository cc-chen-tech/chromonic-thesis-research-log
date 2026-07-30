# Chapter 5 Annealed WLC Rigid-Singularity Design

## Objective

Explain analytically why the finite-persistence annealed WLC binodal is
normalizable while the rigid limit is singular, and derive the leading
high-persistence scaling of:

- the nematic coexistence density;
- the nematic mean chain length;
- the tail exponent;
- the nematic order defect;
- the angular modal resolution required for convergence.

The target is a matched small-angle/long-chain asymptotic theory, not another
fit to the existing `l_p=3...100` table.

## Alternatives considered

### A. Self-consistent angular boundary-layer theory

Reduce the WLC generator near the nematic pole to a two-dimensional radial
harmonic problem, derive its spectral gap and overlap, then close the field
curvature with the small-angle Onsager kernel.  Insert the resulting tail into
chemical-potential and pressure equality to obtain binodal exponents and
prefactors.

This is the selected route because it explains both physical singularity and
modal convergence.

### B. Direct power-law regression of the finite binodal table

This can estimate effective exponents but cannot distinguish asymptotic powers
from the `l_p=30...100` crossover.  It is validation only.

### C. Take `l_p=infinity` inside the finite-modal solver

The limits do not commute: angular localization, modal cutoff, tail length,
and persistence all diverge together.  Taking the rigid limit first recreates
the nonnormalizable annealed rod problem and loses the regularizing boundary
layer.  This route is rejected.

## Local WLC harmonic problem

Write the nonconstant self-consistent field near the nematic pole as

```text
Wbar(theta)=Wmin+k theta^2/2+O(theta^4),
k>0.
```

The WLC generator is

```text
A = (1/(2l_p)) nabla_u^2-Wbar(theta).
```

In the narrow polar layer, `nabla_u^2` becomes the radial two-dimensional
Laplacian.  The dominant eigenproblem is a 2D harmonic oscillator.  Define

```text
alpha=sqrt(k l_p).
```

Then

```text
zeta_max = -Wmin-sqrt(k/l_p)+O(l_p^-1),             (1)
|<1|psi_0>|^2 = 2/alpha+o(alpha^-1),                (2)
1-S_0 = 3/(2alpha)+o(alpha^-1).                     (3)
```

The ground-state segment distribution is

```text
p(t)=alpha/pi exp(-alpha |t|^2)
```

in the two-dimensional small-angle vector `t`.

## Self-consistent Onsager curvature

For two narrow orientations,

```text
|sin gamma| = |t-t'|+O(|t|^3+|t'|^3).
```

For the Gaussian `p(t)`,

```text
K(t)=int p(t') |t-t'| d^2t',
K''(0)=1/2 <1/|t'|>=sqrt(pi alpha)/2.
```

Since `W=2d rho K`, field self-consistency gives

```text
k=d rho sqrt(pi alpha),
alpha=sqrt(k l_p).
```

Solving these equations yields

```text
k=(d rho sqrt(pi))^(4/3) l_p^(1/3),                (4)
alpha=(d rho sqrt(pi))^(2/3) l_p^(2/3),            (5)
sigma_theta=alpha^(-1/2)
           =(d rho sqrt(pi) l_p)^(-1/3).           (6)
```

Thus the required Legendre degree grows as

```text
L_modal=O(sigma_theta^-1)=O((rho l_p)^(1/3)).       (7)
```

This is why a fixed modal cutoff cannot converge uniformly as
`l_p -> infinity`.

## Long-chain tail closure

The dominant spectral contribution to the single-chain partition factor is

```text
Qbar_l ~ A_0 exp(zeta_max l),
A_0=2/alpha.
```

Define the positive tail gap

```text
delta=lambda_eff-zeta_max=-tau_WLC.
```

Mass action gives a geometric dominant tail

```text
rho_l ~ exp(-beta J) A_0 exp(-delta l).
```

Writing `m_N=1/(1-exp(-delta))`, molecular mass balance is

```text
rho_N = exp(-beta J) (2/alpha) m_N(m_N-1).          (8)
```

For a fixed nematic density, equations (5) and (8) would give
`m_N=O(l_p^(1/3))`.  Coexistence pressure changes the density itself, so this
is not yet the binodal exponent.

## High-persistence coexistence balance

The isotropic physical monomer multiplier and pressure are

```text
mu_I(rho)=-log r_I-d pi rho/2,
rho=exp(-beta J) r_I/(1-r_I)^2,

Pi_I=rho/m_I+d pi rho^2/4.                          (9)
```

For the narrow nematic Gaussian,

```text
<|t-t'|>=sqrt(pi/(2alpha)),
Pi_N=rho_N/m_N
     +d rho_N^2 sqrt(pi/(2alpha)).                  (10)
```

The constant-field gauge cancels in the physical nematic multiplier.  Using
the harmonic minimum and gap gives

```text
mu_N=delta-2(d rho_N sqrt(pi))^(2/3) l_p^(-1/3)
     +lower-order terms.                            (11)
```

Pressure equality requires the excluded term in (10) to remain finite.  Let
`rho_N=R l_p^p`; equations (5) and (10) then give

```text
Pi_N,ex=O(l_p^((5p-1)/3)).
```

Therefore

```text
p=1/5.                                              (12)
```

This produces the coupled binodal scaling laws

```text
rho_N ~ R l_p^(1/5),                                (13)
m_N ~ M l_p^(1/2),                                  (14)
delta=-tau_WLC ~ M^(-1) l_p^(-1/2),                 (15)
1-S_N ~ C_S l_p^(-4/5),                             (16)
L_modal=O(l_p^(2/5)).                               (17)
```

The isotropic density tends to a finite limit `rho_I*` defined by

```text
mu_I(rho_I*)=0.                                     (18)
```

Let `Pi_I*=Pi_I(rho_I*)` and `q=exp(-beta J)`.  Pressure equality fixes

```text
R=[sqrt(2) Pi_I*/(d^(2/3) pi^(1/3))]^(3/5),         (19)
M=sqrt(Pi_I*/(sqrt(2) q)),                          (20)
C_S=3/[2(d R sqrt(pi))^(2/3)].                      (21)
```

The leading isotropic correction is `O(l_p^-1/5)` because (11) approaches zero
at that rate.

## Physical conclusion

For every finite `l_p`, `delta>0`, so the annealed nematic tail is
normalizable.  But

```text
delta -> 0,
m_N -> infinity,
rho_N -> infinity,
S_N -> 1,
```

as `l_p -> infinity`.  The finite-persistence binodal therefore does not
approach a finite annealed rigid-rod binodal.  The rigid model is a singular,
nonuniform limit, not the regular endpoint of the WLC coexistence curve.

## Implementation

Create:

```text
src/chromonic/chapter5_wlc_rigid_asymptotics.py
tests/test_chapter5_wlc_rigid_asymptotics.py
scripts/check_chapter5_wlc_rigid_asymptotics.py
research_log/2026-07-12-chapter5-wlc-rigid-asymptotics.md
```

Interfaces:

```text
chapter5_wlc_pole_field_geometry(...)
evaluate_chapter5_wlc_harmonic_localization(...)
solve_chapter5_wlc_rigid_binodal_asymptote(...)
evaluate_chapter5_wlc_rigid_binodal_scaling(...)
```

## Verification gates

1. Modal pole value and curvature agree with direct angular differentiation.
2. For prescribed smooth nematic fields, exact WLC eigenvalue gaps, dominant
   overlaps, and long-chain order approach equations (1)-(3).
3. The Gaussian Onsager curvature integral agrees with direct two-dimensional
   quadrature or Monte Carlo-free radial quadrature.
4. The asymptotic constants satisfy mass, multiplier, and pressure balances.
5. The existing converged `l_p=30,100` binodal points trend toward exponents
   `1/5,1/2,-1/2,-4/5` for `rho_N,m_N,delta,1-S_N` respectively.
6. The checker reports finite-persistence deviations as preasymptotic evidence,
   not as fitted replacement coefficients.
7. No claim of uniform rigid-binodal convergence is allowed.

## Claim boundary

Passing these gates establishes a controlled leading boundary-layer theory and
explains the rigid singularity.  It does not prove all higher-order corrections
or provide a rigorous uniform error bound for the full nonlinear binodal.
