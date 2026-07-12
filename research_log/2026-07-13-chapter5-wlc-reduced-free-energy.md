# Chapter 5 WLC Finite-Amplitude Free-Energy Reduction

## Result

The finite-cutoff annealed WLC equations admit a one-dimensional,
non-polynomial variational reduction.  Fix the leading `P2` field amplitude
`a`, then solve the complete `P4,P6,...` field equations and molecular-mass
constraint.  The only remaining phase equation is the scalar `P2` residual.

This is the appropriate continuation after the subcritical-bifurcation
result.  It retains the exact WLC matrix exponential and annealed length
distribution at finite cutoffs; no fourth- or sixth-order Landau polynomial is
used to extrapolate from the spinodal to coexistence.

## Correct off-shell functional

The existing thermodynamic ledger is an on-shell formula.  It has already
used the field saddle identity

```text
rho sum_k w_k f_k=2U_aniso.
```

Using that ledger directly away from a full field root gives a false profile:
its derivative does not vanish when `R_2=0`.  The missing field-density
Legendre term must be restored.  With

```text
U_aniso=d rho^2 sum_{k>=2} kappa_k f_k^2,
C_field=rho sum_{k>=2} w_k f_k,
```

the reduced variational free energy is

```text
Phi(a;rho)=F_saddle+2U_aniso-C_field.             (1)
```

At a complete field root, `C_field=2U_aniso`, so equation (1) reduces exactly
to the established thermodynamic ledger.  Away from a root, its correction is
nonzero and supplies the physical barrier profile.

For `rho=4.3`, `l_p=10`, lengths `1..3`, and modes through `P12`, the full
nematic field is

```text
a_N=-1.54236342.
```

Near this value, the uncorrected on-shell expression changes monotonically,
whereas equation (1) takes the values

```text
a=-1.56000000  Phi=9.55703432
a=-1.55000000  Phi=9.55693961
a=-1.54236342  Phi=9.55691750
a=-1.54000000  Phi=9.55691964
a=-1.53000000  Phi=9.55697652.
```

Thus the corrected profile is stationary at the independently solved
nematic root.  A centered-difference test at step `1e-4` gives an absolute
derivative below `2e-5`.

## Exact stable-mode elimination

At prescribed amplitude `a`, the unknown vector is

```text
(w_4,w_6,...,w_M,lambda_eff).
```

The solver closes

```text
(R_4,R_6,...,R_M,R_mass)=0                         (2)
```

with damped Newton iteration.  Continuation reuses each converged state as the
next seed.  Scalar sign changes in `R_2` are then bisected while re-solving
equation (2) at every midpoint.

For the reproduction profile `a=0,-0.1,...,-2.0`, this procedure finds exactly
the isotropic stationary point and the finite-amplitude nematic stationary
point.  The latter reproduces all full-root modes, multiplier, mean length,
order parameter, and free energy.

## Coexistence endpoint check

Reproduction command:

```bash
PYTHONPATH=src:. python scripts/check_chapter5_wlc_reduced_free_energy.py
```

The script first solves the established finite-cutoff I-N coexistence problem,
then independently reconstructs both endpoints on the reduced manifold.  It
requires:

- stable-mode and `P2` residual closure;
- zero Legendre correction at both complete phase roots;
- agreement with the full nematic free energy, order, and mean length;
- physical multiplier and pressure equality between I and N.

The generated endpoint values are

| quantity | value |
|---|---:|
| `rho_I` | 2.54101230914 |
| `rho_N` | 2.92532009055 |
| `<l>_I` | 1.74824639507 |
| `<l>_N` | 1.99033873937 |
| `S_N` | 0.615785402095 |
| multiplier residual | 4.70e-13 |
| pressure residual | -5.60e-8 |

The nematic mean length exceeds the isotropic mean length in this reproduction
case, so the finite-amplitude endpoint retains the previously established
long-chain enrichment.

## Physical interpretation

The analytic spinodal and cubic invariant explain why the branch leaves the
isotropic state subcritically.  Equation (1) now supplies the missing global
object: a finite-amplitude landscape in which isotropic and nematic extrema
and the intervening barrier can be compared without extrapolating a local
series beyond its control region.

The next derivation can therefore ask a sharper fractionation question.  Along
the exact constrained path, differentiate the annealed length moments with
respect to `a` and separate:

1. direct orientation-dependent partitioning at fixed density;
2. density displacement along a common tangent;
3. the persistence-length dependence of both contributions.

That decomposition is the appropriate route to a finite-amplitude length
fractionation law.

## Claim boundary

Established here:

- an exact stable-mode elimination at fixed finite modal and length cutoffs;
- the correct off-shell variational functional;
- numerical coincidence of its extrema with complete WLC phase roots;
- reproduction of the existing finite-cutoff coexistence endpoints.

Not established here:

- convergence as the aggregate-length cutoff tends to infinity;
- convergence as the angular modal cutoff tends to infinity;
- a closed analytic formula for the full finite-amplitude profile;
- resolution of the high-rigidity modal boundary layer.

The outstanding modal-cutoff convergence result therefore remains the gate on
an infinite-dimensional claim.
