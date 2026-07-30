# Chapter 6 exact-length full-sphere WLC solvent design

## Objective

Close the largest remaining mismatch in the thesis mainline: the existing
explicit-solvent WLC theory is axisymmetric and uses a finite aggregate-length
cutoff, while the new arbitrary-orientation WLC theory is exact in aggregate
length but has no solvent degree of freedom.

The new closure must combine, in one semi-grand thermodynamic functional:

- annealed stacking and exact infinite aggregate-length sums;
- finite-persistence WLC orientational entropy on the full apolar sphere;
- exact second-virial spherocylinder end, angular, rod-solvent, and
  solvent-solvent terms;
- the optional Maier-Saupe molecular mean field;
- equality of monomer chemical potential, solvent chemical potential, and
  pressure at I-N coexistence.

Salt, counterion binding, crowding, finite-packing corrections, and
material-specific fits remain outside this stage.

## Current evidence and alternatives

The current source already contains two separately verified limits:

1. `chapter6_wlc_solvent.py`: derivative-consistent explicit hard-sphere
   solvent, but axisymmetric and finite in aggregate length.
2. `chapter6_spherical_wlc.py`: arbitrary apolar orientation, stability-aware
   coexistence, and exact infinite aggregate-length sums, but no solvent.

Three implementation routes were considered:

1. Add optional solvent arguments throughout `chapter6_spherical_wlc.py`.
   This would obscure its solvent-free benchmark and complicate every public
   state type.
2. Convert the finite-cutoff solvent solver in place to the spectral full
   sphere. This would remove an independently useful comparison model.
3. Build a new solvent module by composing the verified full-sphere WLC
   transfer/population evaluator with the verified spherocylinder geometry.
   This preserves both limits and makes cross-checks explicit.

Route 3 is selected.

## Exact hard-body geometry

For aggregate contour length `L_n=n L_0`, rod diameter `D`, and solvent sphere
diameter `D_s`, define

```text
b = pi D^2 L_0,
c = 2 pi D^3 / 3,
g = D L_0^2,
A = pi (D+D_s)^2 L_0 / 4,
B = pi (D+D_s)^3 / 6,
C_s = 2 pi D_s^3 / 3.
```

In terms of molecular density `M`, aggregate density `N`, solvent density
`rho_s`, and full-sphere segment modes `s_lm`, the hard contribution is

```text
F_hard = b N M + c N^2
       + g M^2 sum_lm kappa_l s_lm^2
       + rho_s (A M + B N) + C_s rho_s^2.          (1)
```

Equation (1) is exactly the moment reduction of the finite-length
spherocylinder pair volumes; no length cutoff remains.

## Nested scalar elimination

At fixed `M`, harmonic field `h`, and solvent reservoir chemical potential
`mu_s^R`, the WLC spectral population is normalized to `M`. For one trial
effective multiplier `lambda_e`, it gives `a(lambda_e)`, `N(lambda_e)`, and
the exact tail exponent.

The solvent equation is monotone:

```text
R_s = log rho_s + A M + B N + 2 C_s rho_s - mu_s^R = 0.  (2)
```

For `C_s=0`, equation (2) is explicit. Otherwise it is solved by a positive
scalar bracket. The remaining aggregate activity residual is

```text
R_a = log a + beta J + b M + 2 c N + B rho_s = 0,        (3)
lambda_e > epsilon_max(h).                                (4)
```

Equation (3) is monotone only when aggregate-aggregate repulsion exceeds the
solvent-mediated reentrant contribution. The implementation first checks the
sufficient bound

```text
2 c - B^2 rho_s,max / (1 + 2 Cs rho_s,max) >= 0.
```

When it holds, a safeguarded outer bisection in `lambda_e` eliminates both
scalar variables with a global uniqueness certificate. Otherwise the
implementation performs a resolution-limited scan through the large-
`lambda_e` asymptote, rejects detected negative-slope roots, and reports the
lowest detected semi-grand stable root as a diagnostic only. Production phase
and coexistence solvers reject that uncertified reentrant regime.

The physical monomer multiplier is

```text
lambda = lambda_e - b N - 2 g M kappa_0 - A rho_s.       (5)
```

## Semi-grand thermodynamics

The total Helmholtz free-energy density is the verified solvent-free WLC
ledger plus

```text
F_s = rho_s(log rho_s-1)
    + rho_s(A M+B N) + C_s rho_s^2.                       (6)
```

At fixed solvent reservoir, phase selection uses

```text
Omega_s = F - mu_s^R rho_s.                               (7)
```

The virial and Legendre pressures are

```text
Pi_vir = N + rho_s + F_hard + F_MS,
Pi_leg = -Omega_s - lambda M.                             (8)
```

Their equality is an independent derivative-consistency gate.

## Full-sphere stationarity and stability

Solvent interactions are orientation independent, so the nonconstant field
residuals remain

```text
R_h,lm = h_lm - 2 g M kappa_l s_lm
         + 1_(l=2) U M s_lm/5.                            (9)
```

The phase solver works only in the nonconstant harmonic fields; equations
(2)-(4) are re-solved for every trial field. Competing roots use isotropic,
three rotated uniaxial, two biaxial, and continuation seeds.

At a stationary point of the solvent-eliminated semi-grand functional,

```text
H_red = -M [dm/dh]^T [dR_h/dh].                           (10)
```

The full symmetrized spectrum of equation (10), not coordinate-direction
curvatures, determines the tested local minimum. Rotated roots must have the
same scalar thermodynamics and Hessian spectrum.

## Coexistence

At one stable ordered density `M_N`, solve the isotropic branch for

```text
lambda_I(M_I;mu_s^R) = lambda_N(M_N;mu_s^R).              (11)
```

The solvent chemical potentials are already equal by equations (2) and (7).
The remaining residual uses the fixed sign

```text
R_Pi = Pi_I - Pi_N.                                       (12)
```

Only adjacent original valid samples may bracket equation (12). Continuation
root identity and the complete fixed-frame nonconstant harmonic coefficient
vector must be preserved during
the scan and pressure bisection.

## Fractionation and parent composition

For either coexistence phase and every requested integer `n`, reconstruct

```text
rho_n = a exp(-lambda_e n) Q_n(h).                        (13)
```

Report exact aggregate/molecular reconstruction errors, phase enrichment,
mean-length ratio, and the dominant-tail enrichment exponent.

For parent molecular density `M_0` inside the tie line,

```text
phi_N = (M_0-M_I)/(M_N-M_I),
rho_s,0 = (1-phi_N)rho_s,I + phi_N rho_s,N.               (14)
```

Equation (14) reports the closed-parent solvent composition generated by the
semi-grand tie line; it does not impose an independent closed-solvent
constraint.

## Interfaces

Create `src/chromonic/chapter6_spherical_wlc_solvent.py` with:

```text
chapter6_spherical_wlc_solvent_geometry(...)
evaluate_chapter6_spherical_wlc_solvent_reduced_state(...)
solve_chapter6_spherical_wlc_solvent_phase(...)
classify_chapter6_spherical_wlc_solvent_roots(...)
evaluate_chapter6_spherical_wlc_solvent_coexistence_point(...)
scan_chapter6_spherical_wlc_solvent_bracket(...)
solve_chapter6_spherical_wlc_solvent_coexistence(...)
evaluate_chapter6_spherical_wlc_solvent_fractionation(...)
evaluate_chapter6_spherical_wlc_solvent_parent(...)
```

Create a focused test module, deterministic checker, and research log. Do not
modify the dirty Chapter 5 residual/ODF files.

## Verification gates

1. Moment-reduced geometry agrees with explicit finite-length pair sums.
2. Equations (2) and (3) close below `1e-10`; both tails are negative.
3. `D_s=0` and dilute solvent approach the solvent-free full-sphere state.
4. Axisymmetric full-sphere states agree with the existing solvent WLC ledger
   at a common finite-modal benchmark after length-cutoff refinement.
5. Rotated roots have equal semi-grand thermodynamics and Hessian spectra.
6. Coexistence closes monomer, solvent, and pressure residuals below `2e-8`.
7. Explicit length reconstruction agrees with exact spectral moments.
8. The parent molecular and solvent lever rules reconstruct their targets.
9. At least three solvent reservoir values report either validated binodals
   or bounded no-bracket statuses without skipped invalid samples.
10. Degree-4 and degree-8 results are reported separately; modal convergence
    is not inferred from either one alone.

## Claim boundary

Passing these gates establishes, within the globally certified monotone
scalar-activity regime, a homogeneous, exact-in-aggregate-length,
finite-harmonic, arbitrary-apolar-orientation WLC solvent coexistence theory.
It does not establish finite-packing accuracy, electrostatic or ion-specific
physics, spatially modulated phases, or material-specific parameter values.
