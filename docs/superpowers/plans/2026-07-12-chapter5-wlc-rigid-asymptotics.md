# Chapter 5 WLC Rigid-Singularity Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Implement and verify the high-persistence angular boundary-layer and annealed-binodal scaling theory.

**Architecture:** A new asymptotics module converts modal fields to pole geometry, evaluates harmonic WLC predictions, and solves reduced rigid-binodal constants. Exact WLC generators and the converged binodal solver are independent validation paths.

**Tech Stack:** Python 3, NumPy, pytest, existing even-Legendre WLC basis and coexistence solver.

## Global Constraints

- Treat `l_p -> infinity` as a nonuniform limit.
- Keep prescribed-field harmonic checks separate from self-consistent binodal scaling.
- Do not fit exponents or prefactors to finite-`l_p` data.
- Report preasymptotic deviations explicitly.
- Stage only files owned by this plan.

---

### Task 1: Pole Geometry and Harmonic Spectrum

**Files:**
- Create: `src/chromonic/chapter5_wlc_rigid_asymptotics.py`
- Create: `tests/test_chapter5_wlc_rigid_asymptotics.py`

**Interfaces:**
- Produces `Chapter5WLCPoleGeometry`, `Chapter5WLCHarmonicLocalization`, `chapter5_wlc_pole_field_geometry`, and `evaluate_chapter5_wlc_harmonic_localization`.

- [x] **Step 1: Write failing tests**

Verify the modal pole value and curvature

```text
Wmin=sum_n w_n sqrt(2L_n+1),
k=-1/2 sum_n w_n sqrt(2L_n+1)L_n(L_n+1)
```

against direct small-angle field differences. For a smooth one-mode nematic
field at `l_p=100,1000,10000`, compare exact dominant eigenvalue gap and
constant-mode overlap with `sqrt(k/l_p)` and `2/sqrt(k l_p)` and require errors
to decrease.

- [x] **Step 2: Verify RED**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_wlc_rigid_asymptotics.py \
  -W error::RuntimeWarning
```

- [x] **Step 3: Implement pole derivatives and harmonic formulas**

Use exact Legendre values at `mu=1`; reject nonpositive pole curvature.

- [x] **Step 4: Verify GREEN and commit**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_wlc_rigid_asymptotics.py \
  tests/test_chapter5_wlc.py -W error::RuntimeWarning
git add src/chromonic/chapter5_wlc_rigid_asymptotics.py \
  tests/test_chapter5_wlc_rigid_asymptotics.py
git diff --cached --check
git commit -m "feat: derive WLC polar boundary layer"
```

---

### Task 2: Reduced Binodal Constants

**Files:**
- Modify: `src/chromonic/chapter5_wlc_rigid_asymptotics.py`
- Modify: `tests/test_chapter5_wlc_rigid_asymptotics.py`

**Interfaces:**
- Produces `Chapter5WLCRigidBinodalAsymptote`, `solve_chapter5_wlc_rigid_binodal_asymptote`, and `evaluate_chapter5_wlc_rigid_binodal_scaling`.

- [x] **Step 1: Add failing balance tests**

Require the limiting isotropic state to satisfy `mu_I=0`; require the returned
nematic-density amplitude to reproduce `Pi_I*`; and verify the powers
`1/5,1/2,-1/2,-4/5,2/5` for density, mean length, tail gap, order defect, and
modal demand.

- [x] **Step 2: Verify RED**

- [x] **Step 3: Implement the reduced asymptote**

Solve the isotropic scalar root by bisection. Return all prefactors and a
finite-`l_p` prediction containing `rho_I,rho_N,m_N,delta,S_N`, `alpha`, `k`,
and modal scale.

- [x] **Step 4: Run and commit**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_wlc_rigid_asymptotics.py \
  -W error::RuntimeWarning
git add src/chromonic/chapter5_wlc_rigid_asymptotics.py \
  tests/test_chapter5_wlc_rigid_asymptotics.py
git diff --cached --check
git commit -m "feat: derive singular WLC binodal scaling"
```

---

### Task 3: Exact Binodal Trend Validation

**Files:**
- Create: `scripts/check_chapter5_wlc_rigid_asymptotics.py`

**Interfaces:**
- Runs the converged path `l_p=10,30,100`, degree 28, `Lmax=20,40,80,160`, then compares generated endpoints with asymptotic powers.

- [x] **Step 1: Implement the reproduction script**

Print endpoints and the scaled combinations

```text
rho_N/l_p^(1/5),
m_N/l_p^(1/2),
delta*l_p^(1/2),
(1-S_N)l_p^(4/5)
```

plus effective exponents from `l_p=30 -> 100`.

- [x] **Step 2: Run focused and adjacent tests**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_wlc_rigid_asymptotics.py \
  tests/test_chapter5_wlc_bifurcation.py \
  tests/test_chapter5_wlc_fractionation.py tests/test_chapter5_wlc.py \
  -W error::RuntimeWarning
```

- [x] **Step 3: Run the script**

```bash
PYTHONPATH=src:. python -W error \
  scripts/check_chapter5_wlc_rigid_asymptotics.py
```

The checker requires finite roots and negative tails, but reports finite-`l_p`
prefactor deviations rather than treating them as failures.

- [x] **Step 4: Commit**

```bash
git add scripts/check_chapter5_wlc_rigid_asymptotics.py
git diff --cached --check
git commit -m "research: check WLC rigid-limit scaling"
```

---

### Task 4: Research Ledger and Full Regression

**Files:**
- Create: `research_log/2026-07-12-chapter5-wlc-rigid-asymptotics.md`
- Modify: `docs/superpowers/plans/2026-07-12-chapter5-wlc-rigid-asymptotics.md`

**Interfaces:**
- Produces the derivation, generated table, and bounded conclusion.

- [x] **Step 1: Write the research log**

Include the harmonic equations, Gaussian curvature integral, pressure scaling,
prefactors, generated effective exponents, and noncommuting-limit statement.

- [x] **Step 2: Run the full suite and ownership audit**

```bash
PYTHONPATH=src:. pytest -q -W error::RuntimeWarning
git diff main...HEAD -- \
  src/chromonic/chapter5_residual.py tests/test_chapter5_residual.py
git diff --check
```

- [x] **Step 3: Mark complete and commit**

```bash
git add research_log/2026-07-12-chapter5-wlc-rigid-asymptotics.md \
  docs/superpowers/plans/2026-07-12-chapter5-wlc-rigid-asymptotics.md
git diff --cached --check
git commit -m "research: derive WLC rigid-limit singularity"
```

## Final Claim Gate

The strongest allowed claim is:

> The annealed finite-persistence WLC binodal approaches the rigid model
> nonuniformly: angular localization and modal demand diverge while the
> nematic tail gap closes. The leading theory predicts `rho_N~l_p^(1/5)`,
> `<l>_N~l_p^(1/2)`, `-tau~l_p^(-1/2)`, and `1-S_N~l_p^(-4/5)`.

Do not claim a rigorous all-orders error bound.

## Execution Evidence

Completed on 2026-07-12:

```text
rigid-asymptotic plus adjacent WLC tests: 60 passed in 35.66s
generated binodal trend checker: check=passed
full repository suite: 484 passed, 1 failed in 940.55s
```

The sole full-suite failure remains the pre-existing
`tests/test_chapter5_residual.py:4989` missing-attribute assertion.
`git diff main...HEAD` is empty for that test and its production module, so it
is outside this plan's ownership.
