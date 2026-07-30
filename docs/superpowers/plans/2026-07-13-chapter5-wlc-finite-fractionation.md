# Chapter 5 WLC Finite-Amplitude Fractionation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Derive and verify exact finite-amplitude tangent, coexistence-ratio, and long-chain spectral laws for annealed-WLC length fractionation.

**Architecture:** A focused theory module differentiates the stable-mode constrained equations by the implicit-function theorem and factors the exact mass-action density ratio between phases.  Existing constrained-phase and coexistence solvers remain independent numerical references.

**Tech Stack:** Python 3, NumPy, pytest, existing Chapter 5 WLC propagator, reduced-profile, and coexistence APIs.

## Global Constraints

- Do not fit fractionation laws to parameter scans.
- Keep direct, density-gap, and chemical-mismatch contributions separate.
- Require both phase tails to be normalizable before making an infinite-support enrichment claim.
- Treat monotone finite-amplitude response as a checked sufficient condition, not a universal theorem.
- Commit only files owned by this plan.

---

### Task 1: Implicit Finite-Amplitude Fractionation Tangent

**Files:**
- Create: `src/chromonic/chapter5_wlc_finite_fractionation.py`
- Create: `tests/test_chapter5_wlc_finite_fractionation.py`

**Interfaces:**
- Consumes: `Chapter5WLCConstrainedState` and `evaluate_chapter5_wlc_phase_residual(...)`.
- Produces: `Chapter5WLCFractionationTangent` and `evaluate_chapter5_wlc_fractionation_tangent(...)`.

- [x] **Step 1: Write failing tests for equations (1)-(4)**

At a converged constrained state near `a=-1.3`, require:

```python
assert tangent.differentiated_residual_norm < 1e-7
assert tangent.mass_derivative_residual < 1e-8
assert tangent.lambda_effective_derivative == pytest.approx(
    tangent.mass_identity_lambda_derivative, rel=1e-6
)
assert tangent.mean_log_length_derivative == pytest.approx(
    tangent.covariance_mean_log_length_derivative, rel=1e-6
)
```

- [x] **Step 2: Run the focused test and verify import failure**

Run: `PYTHONPATH=src:. pytest tests/test_chapter5_wlc_finite_fractionation.py -q`

Expected: collection fails because the module does not exist.

- [x] **Step 3: Implement implicit differentiation**

Build centered finite-difference matrices for `partial_x R_s` and
`partial_a R_s`, solve equation (1), and evaluate equations (2)-(4) directly
from exact segment ODF coefficients.

- [x] **Step 4: Add independent re-solved finite-difference tests**

Re-solve constrained states at `a+h` and `a-h`.  Compare each length-class
`d log rho_l/da`, `d lambda_eff/da`, and `d log<l>/da` with the implicit
tangent using `h=2e-4` and relative tolerance `2e-5`.

- [x] **Step 5: Run focused and adjacent tests, then commit**

```bash
PYTHONPATH=src:. pytest \
  tests/test_chapter5_wlc_finite_fractionation.py \
  tests/test_chapter5_wlc_reduced_free_energy.py \
  tests/test_chapter5_wlc_fractionation.py -q
git add src/chromonic/chapter5_wlc_finite_fractionation.py \
  tests/test_chapter5_wlc_finite_fractionation.py
git commit -m "feat: derive finite-amplitude WLC fractionation tangent"
```

---

### Task 2: Exact Coexistence and Tail Fractionation Law

**Files:**
- Modify: `src/chromonic/chapter5_wlc_finite_fractionation.py`
- Modify: `tests/test_chapter5_wlc_finite_fractionation.py`

**Interfaces:**
- Consumes: `Chapter5WLCCoexistenceRoot`.
- Produces: `Chapter5WLCCoexistenceFractionationLaw` and `evaluate_chapter5_wlc_coexistence_fractionation(...)`.

- [x] **Step 1: Write failing decomposition tests**

Solve the normalizable `Lmax=20`, `P12`, `l_p=10` coexistence state and require
the sum of orientational advantage, density penalty, and physical-multiplier
mismatch to reproduce direct log density ratios below `1e-10`.

- [x] **Step 2: Implement equations (5)-(7)**

Compute direct ratios, all three decomposition terms, tail exponents, relative
tail exponent, crossover classes, mean-length ratio, and normalizability.

- [x] **Step 3: Verify the physical reproduction case**

Require depleted lengths `1..3`, enriched lengths `4..20`, crossover `3/4`,
positive relative tail exponent, negative I and N tail exponents, and
`<l>_N/<l>_I>1`.

- [x] **Step 4: Verify the spectral slope**

For the last five length classes, compare finite differences of direct log
ratios with the relative tail exponent to absolute tolerance `2e-4`.

- [x] **Step 5: Run focused and adjacent tests, then commit**

```bash
PYTHONPATH=src:. pytest \
  tests/test_chapter5_wlc_finite_fractionation.py \
  tests/test_chapter5_wlc.py \
  tests/test_chapter5_wlc_reduced_free_energy.py -q
git add src/chromonic/chapter5_wlc_finite_fractionation.py \
  tests/test_chapter5_wlc_finite_fractionation.py
git commit -m "feat: derive WLC coexistence fractionation law"
```

---

### Task 3: Reproduction Ledger and Regression

**Files:**
- Create: `scripts/check_chapter5_wlc_finite_fractionation.py`
- Create: `research_log/2026-07-13-chapter5-wlc-finite-fractionation.md`
- Modify: `docs/superpowers/plans/2026-07-13-chapter5-wlc-finite-fractionation.md`

- [x] **Step 1: Add a deterministic reproduction script**

Print tangent closure, mean-length response, crossover, coexistence densities,
mean lengths, three ratio components by length, both tail exponents, and the
relative spectral slope.  End with `check=passed` only when all specification
gates hold.

- [x] **Step 2: Record the derivation and physical mechanism**

Document equations (1)-(7), explain why common `J` cancels directly, and state
how density gap and persistence compete to select the crossover.

- [x] **Step 3: Run checker and focused regression**

```bash
PYTHONPATH=src:. python -W error \
  scripts/check_chapter5_wlc_finite_fractionation.py
PYTHONPATH=src:. pytest \
  tests/test_chapter5_wlc_finite_fractionation.py \
  tests/test_chapter5_wlc_reduced_free_energy.py \
  tests/test_chapter5_wlc_fractionation.py \
  tests/test_chapter5_wlc_subcritical.py -q
```

- [x] **Step 4: Commit the reproduction evidence**

```bash
git add scripts/check_chapter5_wlc_finite_fractionation.py \
  research_log/2026-07-13-chapter5-wlc-finite-fractionation.md
git commit -m "research: validate finite-amplitude WLC fractionation"
```

- [x] **Step 5: Run full regression and ownership audit**

```bash
PYTHONPATH=src:. pytest -q -W error::RuntimeWarning
git diff main...HEAD -- \
  src/chromonic/chapter5_residual.py \
  tests/test_chapter5_residual.py
```

- [x] **Step 6: Record exact evidence and commit the completed plan**

Update this file with exact command output.  Any unrelated existing failure
must remain separate from the fractionation result.

## Final Claim Gate

The allowed conclusion is that annealed-WLC fractionation has an exact
finite-amplitude local response law, an exact coexistence ratio decomposition,
and a spectral long-chain enrichment criterion.  Universal monotonicity and
infinite-modal convergence remain unproved.

## Execution Evidence

Completed on 2026-07-13:

```text
finite-fractionation reproduction script: check=passed
focused tangent, coexistence, reduced-profile, and weak-order tests: 35 passed
full repository suite: 501 passed, 1 failed in 860.37s
```

The sole full-suite failure is the pre-existing
`tests/test_chapter5_residual.py:4989` missing-attribute assertion for
`restart_adjacent_interval_parent_homotopy_constrained_predictor_history`.
The production and test files involved have zero `main...HEAD` diff lines
owned by this finite-fractionation work.
