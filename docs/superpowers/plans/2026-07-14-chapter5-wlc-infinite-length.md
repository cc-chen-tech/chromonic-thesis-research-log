# Chapter 5 Infinite-Length WLC Closure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the annealed aggregate-length cutoff by exact spectral sums and solve the finite-modal infinite-length WLC I-N binodal.

**Architecture:** Add one focused infinite-length module that consumes the existing symmetric WLC generator eigensystem. Separate exact spectral population algebra, homogeneous phase closure, and branch-preserving coexistence so each layer can be tested independently against explicit finite sums and the existing finite-cutoff solver.

**Tech Stack:** Python, NumPy eigensystems and divided differences, pytest, existing Chapter 5 WLC basis/propagator and damped-Newton patterns.

## Global Constraints

- No empirical `1/Lmax` fit or fitted pressure/multiplier offset.
- Require `max(gamma_j-lambda_eff) < 0` before evaluating spectral sums.
- Preserve all finite-support WLC APIs and tests.
- Keep angular modal convergence separate from exact length closure.
- Preserve the unified Onsager-Maier-Saupe field and pressure signs.
- Do not modify unrelated dirty residual, ODF, or linear-stability files.

---

### Task 1: Exact spectral population and omitted-tail moments

**Files:**
- Create: `src/chromonic/chapter5_wlc_infinite.py`
- Create: `tests/test_chapter5_wlc_infinite.py`

**Interfaces:**
- Consumes: `Chapter5WLCPropagatorState` from `chapter5_wlc.py`.
- Produces: `Chapter5WLCSpectralPopulation` and `evaluate_chapter5_wlc_spectral_population(...)`.

- [x] Write failing tests comparing aggregate count, molecular mass, second moment, and all modal molecular densities with an explicit sum through `n=500`.
- [x] Add a failing test that `minimum_length=L+1` equals the complete population minus the explicit `1..L` population.
- [x] Add invalid-input tests for noninteger lower length, nonfinite thermodynamic controls, and nonnegative dominant spectral exponent.
- [x] Run `PYTHONPATH=src:. pytest -q tests/test_chapter5_wlc_infinite.py` and verify the import/API failures.
- [x] Implement stable `h_m`, `h_m'`, `h_m''`, and first divided differences. On the diagonal use `h_m'`; for near-degenerate eigenvalues use the midpoint derivative.
- [x] Contract the divided-difference matrix with every transformed Gaunt tensor and assert internally that its `P0` component agrees with the molecular moment.
- [x] Run the focused tests and commit the spectral population layer.

### Task 2: Infinite homogeneous phase and analytic isotropic branch

**Files:**
- Modify: `src/chromonic/chapter5_wlc_infinite.py`
- Modify: `tests/test_chapter5_wlc_infinite.py`

**Interfaces:**
- Consumes: `evaluate_chapter5_wlc_spectral_population`.
- Produces: `Chapter5WLCInfinitePhaseResidual`, `Chapter5WLCInfinitePhaseRoot`, `Chapter5WLCInfiniteIsotropicState`, `evaluate_chapter5_wlc_infinite_phase_residual(...)`, `solve_chapter5_wlc_infinite_phase(...)`, and `evaluate_chapter5_wlc_infinite_isotropic_state(...)`.

- [x] Write a failing isotropic test for `rho=A r/(1-r)^2`, `N=A r/(1-r)`, mean length `1/(1-r)`, physical multiplier, pressure, and negative tail.
- [x] Write a failing ordered-phase test at nonzero `U` requiring mass and every field residual below `1e-9` and `S>0.1`.
- [x] Write a failing test that the finite `Lmax=40` root evaluated in the infinite equations has a mass residual equal to its exact omitted molecular fraction.
- [x] Implement the infinite state ledger, unified residual (design equation 7), physical multiplier, pressure, and on-shell free energy.
- [x] Implement a damped Newton solve that rejects the isotropic stationary point when an ordered phase is requested.
- [x] Run the focused tests and existing WLC phase/free-energy tests; commit the phase layer.

### Task 3: Branch-preserving infinite I-N coexistence

**Files:**
- Modify: `src/chromonic/chapter5_wlc_infinite.py`
- Modify: `tests/test_chapter5_wlc_infinite.py`

**Interfaces:**
- Consumes: infinite nematic phase solve and analytic isotropic state.
- Produces: `Chapter5WLCInfiniteCoexistenceResidual`, `Chapter5WLCInfiniteCoexistenceRoot`, `evaluate_chapter5_wlc_infinite_coexistence_point(...)`, and `solve_chapter5_wlc_infinite_coexistence(...)`.

- [x] Write failing parameterized tests for `U=(0.0,0.1,0.2,0.4)` seeded from the finite `Lmax=40` roots.
- [x] Require pressure and multiplier closure, `rho_N>rho_I`, `S_N>0`, and both tails negative.
- [x] Implement exact isotropic multiplier elimination and local ordered-branch continuation from the finite seed using small multiplicative density steps.
- [x] Reject any continuation candidate whose order falls below `1e-4`; bisect only a bracket whose endpoints remain ordered.
- [x] Verify finite `Lmax=10,20,40` endpoints approach the infinite root and that the `Lmax=40` discrepancy is commensurate with the exact omitted-mass residual.
- [x] Run focused and adjacent coexistence/fractionation tests; commit the coexistence layer.

**Independent-review corrections:**

- [x] Select the low-density `Pi_I-Pi_N: positive -> negative` crossing independently of whether the initial seed lies on the low- or high-density ordered branch.
- [x] Preserve reverse high-density crossings as explicit direction/bracket diagnostics.
- [x] Make divided-difference degeneracy detection relative to distance from the geometric pole.
- [x] Rewrite large-`m` first and second tail moments as sums of positive terms to avoid cancellation.
- [x] Evaluate the tail prefactor as `exp(m*x)` rather than `exp(x)**m` to avoid exponentiated rounding error.
- [x] Require all three finite cutoff errors and omitted masses to decrease in the reproduction gate.
- [x] Bound the final endpoint-error/omitted-mass ratio on both sides by `[0.25,3]`.

### Task 4: Modal refinement, reproduction, and research record

**Files:**
- Create: `scripts/check_chapter5_wlc_infinite_length.py`
- Create: `research_log/2026-07-14-chapter5-wlc-infinite-length.md`
- Modify: `docs/superpowers/plans/2026-07-14-chapter5-wlc-infinite-length.md`

**Interfaces:**
- Consumes: all infinite-length APIs.
- Produces: one bounded reproduction table and an explicit modal-limit verdict.

- [x] Print finite `Lmax=10,20,40` and infinite endpoints for `U=(0.0,0.1,0.2,0.4)`, including densities, order, mean lengths, both tails, exact omitted mass, and residuals.
- [x] Repeat the infinite solve for `P8,P12,P16` and report modal changes without introducing a length axis.
- [x] Write the derivation, numerical evidence, physical interpretation, and claim boundary. State explicitly whether the length cutoff is removed and whether the angular limit is converged.
- [x] Run `PYTHONPATH=src:. python -W error scripts/check_chapter5_wlc_infinite_length.py` and focused/adjacent tests.
- [x] Run `PYTHONPATH=src:. pytest -q`, obtain independent review, audit ownership, stage only owned files, and commit.
