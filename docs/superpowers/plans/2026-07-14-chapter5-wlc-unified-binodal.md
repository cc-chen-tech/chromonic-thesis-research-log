# Chapter 5 Unified WLC Binodal Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend the existing annealed Chapter 5 WLC free energy and first-order binodal with a derivative-consistent Maier-Saupe interaction.

**Architecture:** Add a backward-compatible optional `maier_saupe_strength=0.0` through the existing phase, free-energy, reduced-profile, coexistence, and fractionation call graph. Reuse all current solvers and add no parallel implementation.

**Tech Stack:** Python, NumPy, pytest, existing Chapter 5 WLC propagator and damped-Newton/bisection solvers.

## Global Constraints

- `U=0` must preserve every existing result.
- Unified `P2` target is `2d rho kappa_2 f_2-U rho f_2/5`.
- Physical mean-field free energy is `F_MS=-U rho^2 S^2/2`.
- Pressure is `rho_agg+d rho^2 sum kappa_k f_k^2+F_MS`.
- Reduced correction is `2(F_aniso+F_MS)-rho w.f`.
- The physical multiplier has no explicit Maier-Saupe constant shift.
- Add the optional keyword after existing numerical controls to preserve positional APIs.
- Do not modify unrelated dirty residual, ODF, or linear-stability files.

---

### Task 1: Unified phase and stationary thermodynamics

**Files:**
- Modify: `src/chromonic/chapter5_wlc.py`
- Modify: `tests/test_chapter5_wlc.py`

- [x] Add failing tests for the nonzero-`U` isotropic Jacobian, ordered phase closure, physical `F_MS`, re-minimized density derivative, pressure identity, invalid `U`, and exact `U=0` regression.
- [x] Run the focused tests and verify failures identify missing keyword/dataclass fields.
- [x] Add `maier_saupe_strength` validation and the `P2` target to phase and fixed-composition residuals.
- [x] Propagate the keyword through phase and fixed-composition solvers.
- [x] Extend `Chapter5WLCFreeEnergyState` with `maier_saupe_free_energy_density`; evaluate equations (5)-(7).
- [x] Run `pytest -q tests/test_chapter5_wlc.py` and verify green.

### Task 2: Unified reduced free-energy manifold

**Files:**
- Modify: `src/chromonic/chapter5_wlc_reduced_free_energy.py`
- Modify: `tests/test_chapter5_wlc_reduced_free_energy.py`

- [x] Add failing tests that a nonzero-`U` constrained state has a nonzero off-shell correction, while an independent full root has zero correction and a stationary reduced derivative.
- [x] Extend the reduced dataclass with physical mean-field and total anisotropic-interaction fields.
- [x] Propagate `U` through constrained solve, profile scan, stationary-point bisection, and root recovery.
- [x] Implement equation (8) and verify the full-root correction vanishes.
- [x] Run reduced-profile tests and preserve every `U=0` reference value.

### Task 3: Unified coexistence and fractionation

**Files:**
- Modify: `src/chromonic/chapter5_wlc.py`
- Modify: `src/chromonic/chapter5_wlc_finite_fractionation.py`
- Modify: `tests/test_chapter5_wlc.py`
- Modify: `tests/test_chapter5_wlc_finite_fractionation.py`

- [x] Propagate `U` through coexistence-point and coexistence-root solvers.
- [x] Add nonzero-`U` tests for two closed roots, negative tails, density jump, and order.
- [x] Propagate `U` through the fractionation tangent residual while keeping the coexistence density-ratio decomposition unchanged.
- [x] Verify equation (11) length by length and record mean-length ratios.
- [x] Run focused coexistence and fractionation tests.

### Task 4: Refinement, reproduction, and research record

**Files:**
- Create: `scripts/check_chapter5_wlc_unified_binodal.py`
- Create: `research_log/2026-07-14-chapter5-wlc-unified-binodal.md`
- Modify: `docs/superpowers/plans/2026-07-14-chapter5-wlc-unified-binodal.md`

- [x] Generate roots for a bounded `U` set at multiple length and modal cutoffs; report failed/lost branches rather than replacing them with fitted offsets.
- [x] Print `rho_I,rho_N,S_N,<n>_I,<n>_N`, tails, pressure/multiplier residuals, and fractionation crossover.
- [x] Write the derivation, finite-cutoff evidence, convergence verdict, and claim boundary.
- [x] Run focused/adjacent tests and the reproduction script.
- [x] Run `PYTHONPATH=src:. pytest -q`, obtain independent review, audit ownership, stage only owned files, and commit.
