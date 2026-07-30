# Chapter 5 Annealed WLC Bifurcation Design

## Objective

Derive and verify a controlled analytic isotropic-to-nematic instability
criterion for the annealed wormlike-chain (WLC) Chapter 5 model.  The result
must expose separately:

1. the exact Onsager angular eigenvalue;
2. the intrachain orientational susceptibility at finite persistence length;
3. the annealed equilibrium length distribution;
4. the density at which the isotropic Hessian first acquires a zero mode.

This is the strict analytic baseline selected before deriving a nonlinear
length-fractionation law or a high-stiffness binodal asymptotic theory.  It does
not add salt, counterions, crowding, a fitted tail penalty, or a new numerical
branch scan.

## Alternatives considered

### A. Exact isotropic WLC response in the Legendre eigenbasis

Linearize the WLC propagator at zero nonconstant field, evaluate its second
Frechet derivative analytically, and combine it with the exact Onsager
eigenvalues and geometric annealed distribution.  This gives a scalar closed
criterion for every even angular mode and controlled rigid/flexible limits.

This is the selected route.  It explains the mechanism and can be checked
directly against the nonlinear residual Jacobian already implemented in
`chapter5_wlc.py`.

### B. Numerical Jacobian followed by fitted scaling laws

Differentiate the full residual numerically over density and persistence
length, then fit the smallest eigenvalue.  This is useful as an independent
check but cannot establish why the second length moment is replaced by a
finite WLC susceptibility.  It is therefore validation only.

### C. Full cubic Landau expansion immediately

Expand the WLC free energy through third or fourth order in `P2`, eliminate all
stable modes, and derive the post-bifurcation amplitude equation.  This would
address transition order but repeats the unstable high-order-coefficient
problem before the linear WLC normalization is fixed.  It is deferred until
the exact linear baseline passes.

## Model and isotropic branch

Use the conventions of `chapter5_wlc.py`:

```text
phi_n(mu) = sqrt(4n+1) P_(2n)(mu),  mu in [0,1],
K[phi_n] = kappa_(2n) phi_n,
rho_l = exp[-beta J-lambda_eff l+log Qbar_l],
rho = sum_l l rho_l.
```

At the isotropic point the nonconstant field vanishes, `Qbar_l=1`, and

```text
rho_l = q r^l,
q = exp(-beta J),
r = exp(-lambda_eff).
```

For an infinite length support, normalizability requires `0<r<1` and

```text
rho = q r/(1-r)^2,
m = <l>_aggregate = 1/(1-r)
  = [1+sqrt(1+4 rho/q)]/2.
```

The isotropic length distribution is independent of persistence length because
the zero-field WLC propagator maps the constant mode to itself with unit
partition factor.

## Exact single-chain susceptibility

For angular degree `L=2n`, the zero-field WLC generator has relaxation rate

```text
a_L = L(L+1)/(2 l_p).
```

Perturb the nonconstant field by `w_L phi_n`.  Orthogonality gives
`T_n,00=0` and `T_n,0n=1`.  The only second-order return path contributing to
`Qbar_l` is therefore `0 -> n -> 0`:

```text
log Qbar_l = w_L^2 I_l(a_L) + O(w_L^3),
I_l(a) = integral_0^l (l-s) exp(-a s) ds
       = l/a-(1-exp(-a l))/a^2.
```

Since the segment ODF coefficient is

```text
f_l,L = -(1/l) partial log Qbar_l/partial w_L,
```

its linear response is

```text
f_l,L = -chi_l(a_L) w_L + O(w_L^2),
chi_l(a) = 2/a - 2[1-exp(-a l)]/(a^2 l)
         = 2l [a l-1+exp(-a l)]/(a l)^2.
```

Required limits are

```text
a l -> 0: chi_l = l-a l^2/3+a^2 l^3/12+O(a^3 l^4),
l -> infinity at fixed l_p: chi_l -> 2/a.
```

Thus a rigid aggregate responds in proportion to its full length, whereas a
long flexible chain has only a finite correlated contour length.

## Modal instability criterion

The total segment mode is

```text
F_L = rho^(-1) sum_l l rho_l f_l,L.
```

Linearizing the field equation

```text
w_L = 2 d rho kappa_L F_L
```

gives a diagonal isotropic field Jacobian

```text
R_L = [1-g_L] w_L,
g_L = -2 d kappa_L sum_l l rho_l chi_l(a_L).
```

The molecular-mass equation has no term linear in any nonconstant angular
field, so `lambda_eff` does not mix into this block.  An angular mode loses
stability when

```text
g_L = 1.
```

For the leading nematic mode, `kappa_2=-pi/32`, hence

```text
(d pi/16) sum_l l rho_l chi_l(3/l_p) = 1.        (1)
```

The production diagnostic must compute all retained even-mode gains and show
that `L=2` reaches one first.  This checks both the angular eigenvalue ordering
and the WLC relaxation penalty rather than assuming `P2` by construction.

## Infinite-support closed form

Define the molecular-weighted susceptibility

```text
chi_bar(r,a) = [sum_l l q r^l chi_l(a)]/rho.
```

Geometric summation gives

```text
chi_bar(r,a)
  = 2/a * [1-(1-r)(1-exp(-a))/(a(1-r exp(-a)))].       (2)
```

Equation (1) becomes the single scalar equation

```text
(d pi/16) rho chi_bar(r(rho),3/l_p) = 1.               (3)
```

This is the analytic annealed-WLC spinodal.  It contains no angular grid,
length cutoff, or fitted coefficient.

## Controlled limits and predicted law

### Rigid limit

As `l_p -> infinity`,

```text
chi_bar -> (1+r)/(1-r) = 2m-1 = sqrt(1+4 rho/q),
(d pi/16) rho sqrt(1+4 rho/q) = 1.                    (4)
```

This recovers the annealed rigid-rod second-moment enhancement.  In the
strong-assembly regime `rho/q >> 1`,

```text
rho_c ~ [8 sqrt(q)/(pi d)]^(2/3).
```

### High-stiffness correction

Let `rho_0` solve (4) and let

```text
m_0 = [1+sqrt(1+4 rho_0/q)]/2.
```

Expansion of (3), including the density dependence of the annealed length
distribution, gives

```text
rho_c(l_p)
  = rho_0 [1+(2m_0-1)/l_p+O(l_p^-2)].                (5)
```

Finite flexibility therefore raises the isotropic spinodal.  Equation (5) is
the first high-rigidity asymptotic result to be tested before any binodal
expansion.

### Long-chain flexible limit

For `r -> 1` at fixed finite `l_p`, equation (2) tends to

```text
chi_bar -> 2 l_p/3,
rho_c -> 24/(pi d l_p).                               (6)
```

This saturation is the analytic regularization mechanism: increasing chain
length no longer increases orientational gain without bound because tangent
correlations persist over only `O(l_p)` contour length.

## Implementation

Create a focused module rather than modifying `chapter5_wlc.py`:

```text
src/chromonic/chapter5_wlc_bifurcation.py
tests/test_chapter5_wlc_bifurcation.py
scripts/check_chapter5_wlc_bifurcation.py
research_log/2026-07-12-chapter5-wlc-bifurcation.md
```

Public interfaces:

```text
wlc_single_chain_susceptibility(lengths, angular_degree, persistence_length)
evaluate_chapter5_wlc_bifurcation(...)
chapter5_wlc_infinite_susceptibility(...)
solve_chapter5_wlc_infinite_spinodal(...)
chapter5_wlc_rigid_spinodal(...)
chapter5_wlc_high_stiffness_spinodal(...)
```

The finite diagnostic reports ratio, aggregate mean length, every modal gain,
the leading degree, and the `P2` residual eigenvalue.  The infinite-support
solver reports `rho_c`, `r_c`, `m_c`, `chi_bar`, and the residual of (3).

## Verification gates

1. `chi_l` agrees with a central second derivative of `log Qbar_l`.
2. The analytic diagonal `1-g_L` agrees with the full nonlinear phase-residual
   Jacobian; field-to-mass and off-diagonal modal derivatives vanish.
3. `P2` is the leading unstable mode over the reproduction cases.
4. Finite-cutoff spinodals approach equation (3) as `Lmax` increases.
5. Equation (2) agrees with direct geometric summation.
6. The rigid limit agrees with equation (4).
7. The error of equation (5) scales as `O(l_p^-2)`.
8. The long-chain limit agrees with equation (6).
9. The checker exits nonzero for any failed identity and writes no fitted
   parameters.

## Claim boundary

Passing these gates establishes an analytic isotropic spinodal and its
finite-flexibility mechanism.  It does not establish the first-order I-N
binodal, the nonlinear post-bifurcation amplitude, or a coexistence
fractionation law.  Those require free-energy equality and nonlinear stable
mode elimination and remain the next two derivation stages.
