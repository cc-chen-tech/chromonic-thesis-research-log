# Chapters 1-6 status after the Chapter 5 minimal paper package

## Purpose

This note restores the full thesis objective after compressing the Chapter 5
annealed-WLC result into a minimal paper. The paper package is complete and
reproducible, but the broader Chapters 1-6 program is not complete.

## Chapter 5 result now closed at paper-package level

The tracked package
[`paper/chapter5-minimal/`](../paper/chapter5-minimal/README.md) establishes,
within the fixed axisymmetric annealed WLC-Onsager model:

1. an exact all-length isotropic `P2` instability criterion;
2. an exact-in-length spectral fractionation identity and verified positive
   nematic tail advantage at nine coexistence endpoints;
3. positive finite-persistence tail gaps at those endpoints;
4. a conditional high-rigidity balance predicting
   `rho_N~l_p^(1/5)`, `<n>_N~l_p^(1/2)`,
   `tau~l_p^(-1/2)`, and `1-S_N~l_p^(-4/5)`;
5. a self-contained reproducibility path verified from a clean Git tree.

This is a real closure of the Chapter 5 mechanism line, not a closure of every
model or limit in Chapters 1-6.

## Requirement-by-requirement status

| Thesis problem | Current evidence | Status after this package | What remains |
|---|---|---|---|
| Chapter 5 `G_hat`, `H(theta)`, and `lambda_1` | Even-Legendre isotropic spectrum, exact `P2` susceptibility, finite-modal nonlinear WLC stationarity, and residual gates | Substantially closed for homogeneous axisymmetric finite angular bases | A uniform continuum-angular nonlinear theorem, especially as `l_p->infinity` |
| I-N coexistence and length fractionation | Equal physical monomer multiplier and pressure, exact all-length spectral populations, 9-point modal continuation, exact fractionation identity | Binodal endpoints and length fractionation closed on the validated branch | Existence/uniqueness for every finite `l_p`, a uniform binodal error theorem, and a parent-dependent lever-rule phase-fraction map |
| Chapter 6 arbitrary orientation entropy | Rotationally invariant full-sphere functional and finite-modal Hessian stability through degree 12 | Supporting local stability only | Continuum full-sphere control, finite-diameter binodal, and exclusion of disconnected biaxial or spatially modulated phases |
| Unified Onsager and Maier-Saupe free energy | Separate tracked free-energy ledgers and exploratory unified modules | Not part of the closed central result | One derivative-consistent, reproducible phase diagram with both interactions active and no fitted phase offset |
| Solvent, salt, counterion, and crowding | Exploratory ledgers and solvent-support calculations exist | Deliberately deferred | Introduce only after the unified dry theory is closed, with parameters derived from a reservoir or microscopic model |
| Physical mechanism for length trends | Ordering-tail advantage, persistence-limited response, and singular rigid-limit feedback are now explicit | Closed for the annealed axisymmetric second-virial model | Determine how finite diameter, mean-field attraction, and material-specific electrostatics alter or compete with this mechanism |

## Fixed claim boundary

The Chapter 5 package does not prove the complete chromonic material theory,
the continuum arbitrary-orientation Chapter 6 binodal, the unified
Onsager-Maier-Saupe phase diagram, or solvent/salt/counterion/crowding effects.
It also does not prove that the first-order binodal is a continuation of the
isotropic spinodal.

## Next controlled theoretical target

The next target should remain analytic rather than mechanism-accumulating:

```text
finite-modal full-sphere stability
    -> continuum angular control or an explicit failure mode
    -> finite-diameter arbitrary-orientation binodal
    -> derivative-consistent Onsager/Maier-Saupe unification
    -> only then reservoir-derived solvent or electrostatic terms.
```

The first concrete gate is to determine whether the minimum physical
full-sphere curvature remains separated from zero as angular degree grows, or
to derive the mode and scaling by which it closes. This directly advances the
original Chapter 6 problem without diluting the Chapter 5 contribution.
