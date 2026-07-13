# Chapter 6 Full-Sphere Annealed Closure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Implement and verify the exact-infinite annealed rigid-spherocylinder stationary theory on full `S^2`, then construct a stability-aware homogeneous I-N coexistence diagnostic and solve it only if a pressure bracket exists.

**Architecture:** Add one focused module that represents the complete length population by a nodewise geometric ratio `r(u)`, sums all lengths analytically, and reuses the public Chapter 6 full-sphere kernels. Build the population/free-energy ledger first, then a backtracked stationary solver, competing-root classifier, and outer two-density coexistence residual. Preserve the existing axisymmetric WLC and fixed-length Chapter 6 implementations as independent references.

**Tech Stack:** Python 3.9+, NumPy, pytest, `chromonic.chapter6_spherical_entropy` public quadrature/kernel/free-energy APIs.

## Global Constraints

- Conserve only `M=sum_n n int psi_n dmu_0`; aggregate length is annealed.
- Sum every integer length `n>=1` analytically; no thermodynamic `Lmax` is allowed.
- Require `max log r<0` before evaluating geometric denominators.
- Keep every sphere field exactly apolar during evaluation and iteration.
- Call solver results stationary roots, not equilibrium phases.
- Hard-particle excess is exact only through second order in density; Maier-Saupe remains phenomenological.
- Do not modify dirty Chapter 5 residual files or the untracked axisymmetric Chapter 6 entropy draft.
- Use TDD and commit only the files owned by each task.

---

### Task 1: Exact Full-Sphere Annealed Population

**Files:**
- Create: `src/chromonic/chapter6_spherical_annealed.py`
- Create: `tests/test_chapter6_spherical_annealed.py`

**Interfaces:**
- Consumes: `Chapter6SphereQuadrature`.
- Produces: `Chapter6SphericalAnnealedPopulation` and `evaluate_chapter6_spherical_annealed_population(quadrature, molecular_density, log_ratios)`.

- [x] **Step 1: Write failing tests for exact geometric moments**

Test a nonaxisymmetric apolar `log r` field. Compare nodewise aggregate,
molecular, and second moments with explicit sums over `n=1..400`. Require
global molecular density to equal the prescribed value to `2e-13`.

```python
population = evaluate_chapter6_spherical_annealed_population(
    sphere, molecular_density=0.7, log_ratios=log_r
)
assert population.molecular_density == pytest.approx(0.7, abs=2e-13)
assert np.max(abs(population.aggregate_orientation_density-explicit_n)) < 2e-12
assert np.max(abs(population.molecular_orientation_density-explicit_m)) < 2e-12
```

- [x] **Step 2: Verify RED**

Run: `pytest -q tests/test_chapter6_spherical_annealed.py -k population`

Expected: collection fails because `chromonic.chapter6_spherical_annealed` does not exist.

- [x] **Step 3: Implement stable geometric sums**

Validate a finite two-dimensional one-row field, exact antipodal symmetry, and
strictly negative `log_ratios`. Use `-expm1(log_r)` for `1-r`, compute raw
moments, and choose `amplitude=molecular_density/int raw_M`.

- [x] **Step 4: Add failure tests**

Reject non-apolar fields, nonnegative tail nodes, wrong shapes, nonpositive
density, and a quadrature whose normalized weights were altered.

- [x] **Step 5: Verify GREEN and commit**

Run: `pytest -q tests/test_chapter6_spherical_annealed.py -k population`

Commit: `git commit -m "feat: sum full-sphere annealed populations"`

---

### Task 2: Unified Infinite-Length Free-Energy Ledger

**Files:**
- Modify: `src/chromonic/chapter6_spherical_annealed.py`
- Modify: `tests/test_chapter6_spherical_annealed.py`

**Interfaces:**
- Consumes: Task 1 population and public Onsager/tensor operators.
- Produces: `Chapter6SphericalAnnealedState` and `evaluate_chapter6_spherical_annealed_state(...)`.

- [x] **Step 1: Write failing finite-sum reconstruction test**

Reconstruct `psi_n=a r^n` for `n=1..120`, convert each class into density and
ODF, and compare stacking, ideal, hard, Maier-Saupe, total free energy, and
pressure with `evaluate_chapter6_spherical_free_energy`. Require the difference
to be bounded by the explicitly computed omitted aggregate and molecular tail.

- [x] **Step 2: Verify RED**

Run: `pytest -q tests/test_chapter6_spherical_annealed.py -k ledger`

Expected: import failure for the missing state evaluator.

- [x] **Step 3: Implement equations (1), (6)-(8)**

Store the geometric population, Onsager action on `M(u)`, orientation tensor,
`P2` action, all free-energy terms, amplitude residual, local/gauge multiplier,
field residual, `beta_mu_m=-lambda`, virial pressure, Legendre pressure, and
their discrepancy. Do not enumerate lengths in production code.

- [x] **Step 4: Add isotropic analytic reference test**

Solve equation (9) by scalar bisection, verify `N=M(1-r)`, zero tensor order,
the continuum `pi/4` trend under sphere refinement, and both pressure forms.

- [x] **Step 5: Verify GREEN and commit**

Run: `pytest -q tests/test_chapter6_spherical_annealed.py -k 'ledger or isotropic'`

Commit: `git commit -m "feat: derive full-sphere annealed thermodynamics"`

---

### Task 3: Backtracked Stationary-Root Solver

**Files:**
- Modify: `src/chromonic/chapter6_spherical_annealed.py`
- Modify: `tests/test_chapter6_spherical_annealed.py`

**Interfaces:**
- Consumes: Task 2 evaluator.
- Produces: `Chapter6SphericalAnnealedRoot` and `solve_chapter6_spherical_annealed_phase(...)`.

- [x] **Step 1: Write failing isotropic and ordered root tests**

Require an isotropic seed to reproduce the analytic state. Use a rotated Watson
log-ratio seed in a parameter regime with nonzero `U`; require amplitude and
field residuals below `1e-8`, exact apolarity, negative tail gap, and a
nonincreasing free-energy history.

- [x] **Step 2: Verify RED**

Run: `pytest -q tests/test_chapter6_spherical_annealed.py -k stationary`

Expected: import failure for the missing solver.

- [x] **Step 3: Implement scalar-shift fixed-point iteration**

For each current state, form `s=-2D K[M]+U P[M]`. Bisect the additive shift
`c` in `log r=c+s` until the amplitude residual vanishes. Mix current and
target log ratios, project onto exact antipodal pairs, and halve the mix until
free energy does not increase. Return `stationary=True` only when amplitude,
field, pressure-identity, and tail gates all pass.

- [x] **Step 4: Add strong-field and invalid-seed tests**

Require finite log ratios when linear ratios underflow. Reject any initial
field with `max log r>=0` or broken apolarity.

- [x] **Step 5: Verify GREEN and commit**

Run: `pytest -q tests/test_chapter6_spherical_annealed.py -k stationary`

Commit: `git commit -m "feat: solve full-sphere annealed stationary roots"`

---

### Task 4: Competing Roots and Perturbation Stability

**Files:**
- Modify: `src/chromonic/chapter6_spherical_annealed.py`
- Modify: `tests/test_chapter6_spherical_annealed.py`

**Interfaces:**
- Consumes: Task 3 roots and `chapter6_watson_odfs` director conventions.
- Produces: `Chapter6SphericalAnnealedCompetition` and `classify_chapter6_spherical_annealed_competing_roots(...)`.

- [x] **Step 1: Write failing unstable-isotropic test**

Choose a strong mean-field regime where the isotropic Euler root exists but a
Watson-seeded stationary root has lower free energy. Require the classifier to
retain both roots and select the ordered sampled root.

- [x] **Step 2: Verify RED**

Run: `pytest -q tests/test_chapter6_spherical_annealed.py -k competition`

Expected: import failure for the missing classifier.

- [x] **Step 3: Implement distinct-root and curvature ledgers**

Run isotropic, three rotated uniaxial, and two biaxial seeds. Deduplicate roots
by free energy and tensor eigenvalues. For each root, evaluate symmetric finite
log-ratio perturbations along five real quadrupolar fields and record the
minimum central curvature. Select the lowest free-energy stationary sampled
root; expose `sampled_preferred`, `tested_local_minimum`, and all failures.

- [x] **Step 4: Verify rotation covariance and claim boundary**

Rotate all seeds by one generic matrix. Require the preferred free energy and
tensor eigenvalues to remain invariant within angular-cutoff error. Never name
the result a global minimum.

- [x] **Step 5: Verify GREEN and commit**

Run: `pytest -q tests/test_chapter6_spherical_annealed.py -k 'competition or rotation'`

Commit: `git commit -m "feat: classify full-sphere annealed roots"`

---

### Task 5: Homogeneous I-N Coexistence Diagnostic

**Files:**
- Modify: `src/chromonic/chapter6_spherical_annealed.py`
- Modify: `tests/test_chapter6_spherical_annealed.py`
- Create: `scripts/check_chapter6_spherical_annealed.py`
- Create: `research_log/2026-07-13-chapter6-spherical-annealed.md`

**Interfaces:**
- Consumes: Task 4 phase competition.
- Produces: `Chapter6SphericalAnnealedCoexistenceResidual`, `Chapter6SphericalAnnealedBracketScan`, `evaluate_chapter6_spherical_annealed_coexistence_residual(...)`, and `scan_chapter6_spherical_annealed_coexistence_bracket(...)`.

- [x] **Step 1: Write failing thermodynamic residual test**

Given two stationary roots, verify equation (10) is exactly the difference of
their stored monomer chemical potentials and virial pressures. Reject roots
with nonnormalizable tails, missing order, or a sampled lower competitor.

- [x] **Step 2: Verify RED**

Run: `pytest -q tests/test_chapter6_spherical_annealed.py -k coexistence`

Expected: import failure for the missing coexistence interfaces.

- [x] **Step 3: Implement warm-start stationary-sample bracket scan**

Continue a strictly decreasing ordered-density schedule from an ordered seed.
At each point solve the isotropic density with exactly equal monomer chemical
potential, then evaluate the pressure mismatch, order, stationarity, and tail
normalizability. Only launch an outer root solve after adjacent valid points
show a pressure sign change. The tested pure-hard rigid samples showed no such
change, so the implementation returns an explicit no-sign-change status instead
of an unsupported candidate. Warm starts do not by themselves prove that all
samples belong to one continuous stable branch.

- [x] **Step 4: Build deterministic reproduction and convergence gates**

The checker must report finite-sum reconstruction, isotropic angular refinement,
stationarity, pressure identity, competition, coexistence residuals, and a
three-level sphere-cutoff comparison. The research log must state whether a
coexistence candidate was found and which global/minimum claims remain open.

- [x] **Step 5: Run final verification**

```bash
python -m py_compile src/chromonic/chapter6_spherical_annealed.py scripts/check_chapter6_spherical_annealed.py
pytest -q tests/test_chapter6_spherical_annealed.py
pytest -q tests/test_chapter6_spherical_entropy.py tests/test_chapter5_wlc_infinite.py
PYTHONPATH=src:. python scripts/check_chapter6_spherical_annealed.py
git diff --check
```

- [x] **Step 6: Request independent review and commit**

Review normalization, geometric sums, pair factors, pressure/chemical-potential
signs, normalizability, apolarity, stationary-vs-minimum language, branch
selection, and cutoff claims.

Commit: `git commit -m "research: close full-sphere annealed rigid samples"`

## Execution Outcome

All implementation and verification tasks passed. No coexistence candidate was
created because the four warm-start stationary samples at each of three sphere
cutoffs retained positive equal-chemical-potential pressure residuals. The
delivered endpoint is therefore a stability-aware no-sign-change diagnostic,
with explicit insufficient/interrupted-sample states, not an outer binodal root.
