# Chapter 5 Exact-Infinite WLC Fractionation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Derive and validate the exact all-length I-N fractionation law on the modal-converged annealed WLC binodal.

**Architecture:** Add one read-only diagnostic layer over `Chapter5WLCInfiniteCoexistenceRoot`. Reconstruct each requested length class by stable spectral log-sum-exp, decompose the ratio into orientation, constant-field, and physical-multiplier terms, and compose the result with the existing rigid-limit continuation without introducing another phase solver.

**Tech Stack:** Python, NumPy, pytest, existing exact-infinite WLC spectral closure and rigid-limit continuation.

## Global Constraints

- Baseline reproduction is exactly `U=0`, `beta=1`, `J=0`, `d=1`.
- No aggregate-length cutoff may enter the thermodynamic root or moment calculation.
- Requested crossover diagnostics must use the contiguous integer grid `1..N`.
- No fitted exponent, prefactor, pressure, multiplier, or crossover correction.
- Consume only converged physical I-to-N roots with normalizable tails.
- Keep angular nonuniformity as an analytic prediction, not a numerical claim.
- Do not modify unrelated dirty residual, ODF, or linear-stability files.

---

### Task 1: Exact spectral fractionation identity

**Files:**
- Create: `src/chromonic/chapter5_wlc_infinite_fractionation.py`
- Create: `tests/test_chapter5_wlc_infinite_fractionation.py`

**Interfaces:**
- Consumes: `Chapter5WLCInfiniteCoexistenceRoot` and a one-dimensional integer length array.
- Produces: `Chapter5WLCInfiniteFractionationLaw` and `evaluate_chapter5_wlc_infinite_fractionation(...)`.

- [x] Write a failing test that obtains the existing `l_p=10`, degree-12 exact-infinite coexistence root and evaluates lengths `1..80`.
- [x] Require rejection of unconverged roots, noninteger lengths, duplicate/nonincreasing lengths, and nonpositive lengths.
- [x] Implement nematic log densities with

```python
log_terms = np.log(weights[positive])[:, None] + np.outer(
    exponents[positive], lengths
)
maximum = np.max(log_terms, axis=0)
log_nematic_without_q = maximum + np.log(
    np.sum(np.exp(log_terms - maximum), axis=0)
)
```

- [x] Implement isotropic log densities as `n*log(r_I)` and verify the common `exp(-beta*J)` factor cancels.
- [x] Re-evaluate finite-length propagator partition factors at the requested lengths and require equation (4) to reconstruct every direct spectral log ratio below `2e-11`.
- [x] Decompose equation (5) using the two constant fields and physical multiplier residual; require its maximum reconstruction error below `2e-11`.
- [x] Record exact phase means, mean ratio, two absolute tails, relative tail, dominant degenerate weight, tail crossover, sampled depleted/enriched classes, and normalizability.
- [x] Verify the terminal increments of `L_n` approach the exact relative-tail exponent and commit the exact law.

### Task 2: Exact-infinite rigid fractionation scaling

**Files:**
- Modify: `src/chromonic/chapter5_wlc_infinite_fractionation.py`
- Modify: `tests/test_chapter5_wlc_infinite_fractionation.py`

**Interfaces:**
- Consumes: `Chapter5WLCInfiniteRigidRefinement` and two persistence-window endpoints.
- Produces: `Chapter5WLCInfiniteRigidFractionationPowers` and `evaluate_chapter5_wlc_infinite_rigid_fractionation_powers(...)`.

- [x] Add a test using the validated schedule through `l_p=300`; evaluate only final-modal roots.
- [x] Compute exact logarithmic powers of `<n>_N/<n>_I` on `(30,100)` and `(100,300)` without fitting.
- [x] Require the high-window power to lie within `0.06` of `1/2` and improve over the lower window.
- [x] Compare each relative tail with `Lambda_I=-log(r_I*)` and require the high-persistence error to decrease.
- [x] Record exact sampled crossover, spectral tail crossover, asymptotic crossover, and each ratio to `<n>_N`.
- [x] Require the sampled crossover to be nondecreasing, its endpoint ratio to `<n>_N` to decrease, and the continuous spectral ratio to decrease pointwise.
- [x] Keep mean-ratio and crossover prefactor errors diagnostic-only; commit the rigid diagnostics.

### Task 3: Reproduction and bounded research record

**Files:**
- Create: `scripts/check_chapter5_wlc_infinite_fractionation.py`
- Create: `research_log/2026-07-14-chapter5-wlc-infinite-fractionation.md`
- Modify: `docs/superpowers/plans/2026-07-14-chapter5-wlc-infinite-fractionation.md`

**Interfaces:**
- Consumes: the Task 1 law, Task 2 powers, and the validated paired modal schedule.
- Produces: one reproducible exact-infinite endpoint/fractionation table and a claim-bounded derivation record.

- [x] Start from a finite `l_p=10` seed only for initialization, then use exact-infinite roots for every reported quantity.
- [x] Print `rho_I,rho_N,<n>_I,<n>_N`, mean ratio, both tails, relative tail, sampled and spectral crossovers, crossover-to-mean ratio, modal error, and transition direction.
- [x] Print both effective-power windows and all predetermined pass/fail gates.
- [x] Write equations (1)-(13), numerical evidence, comparison with the obsolete `Lmax=160` reproduction, prefactor discrepancies, and claim boundary.
- [x] Run the reproduction plus exact-infinite, rigid-limit, and previous fractionation tests.

### Task 4: Independent review, full verification, and owned commit

**Files:**
- Modify only Task 1-3 owned files if review finds issues.

- [x] Obtain independent review of spectral weights, degeneracy handling, thermodynamic decomposition signs, crossover claims, and rigid-limit gates.
- [x] Run `PYTHONPATH=src:. pytest -q`; distinguish the known unrelated dirty-worktree `chapter5_residual` failure.
- [x] Run `git diff --check` and compile the new module/script.
- [x] Audit staged paths against the owned list and commit only the exact-infinite fractionation files.
