# Chapter 6 Full-Sphere WLC Coexistence Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add stability-aware full-sphere WLC I-N coexistence, exact length fractionation, and the molecular-density lever rule without a chain-length cutoff.

**Architecture:** Eliminate aggregate activity at fixed density, classify sampled stationary roots through reduced-free-energy perturbations, eliminate monomer multiplier equality analytically against the isotropic branch, and solve the remaining pressure residual only inside an adjacent valid bracket. Verify the machinery against Chapter 5 before assessing finite spherocylinders.

**Tech Stack:** Python 3.9+, NumPy, pytest; existing `chapter5_wlc_infinite` and `chapter6_spherical_wlc` APIs.

## Global Constraints

- Preserve `R_Pi=Pi_I-Pi_N` everywhere.
- Sum all aggregate lengths spectrally; no `Lmax` in production.
- Warm starts do not prove branch continuity or global stability.
- Only adjacent original valid samples may bracket pressure.
- Keep degree-4 benchmark claims separate from modal convergence.
- Do not modify dirty Chapter 5 residual, ODF, or open-problem files.
- Use TDD and commit only owned files.

---

### Task 1: Fixed-Density Activity Elimination

**Files:**
- Modify: `src/chromonic/chapter6_spherical_wlc.py`
- Modify: `tests/test_chapter6_spherical_wlc.py`

**Interfaces:**
- Produces: `Chapter6SphericalWLCReducedState` and `evaluate_chapter6_spherical_wlc_reduced_state(...)`.

- [x] Write failing isotropic, uniaxial, and biaxial activity tests requiring
  `|R_a|<1e-11`, strict tail normalizability, and fixed molecular mass.
- [x] Run `pytest -q tests/test_chapter6_spherical_wlc.py -k reduced_state` and
  verify missing-interface RED.
- [x] Implement a safeguarded scalar bracket in `lambda_effective` above the
  transfer dominant eigenvalue; return the phase residual and bracket history.
- [x] Add failures for an unbracketable tail, invalid tolerance, and malformed
  field vectors.
- [x] Verify GREEN and commit:
  `git commit -m "feat: eliminate full-sphere WLC activity"`.

---

### Task 2: Competing Roots And Curvature

**Files:**
- Modify: `src/chromonic/chapter6_spherical_wlc.py`
- Modify: `tests/test_chapter6_spherical_wlc.py`

**Interfaces:**
- Produces: `Chapter6SphericalWLCCompetition` and `classify_chapter6_spherical_wlc_competing_roots(...)`.

- [x] Write a failing strong-order test in which isotropic and ordered Euler
  roots both exist but reduced-free-energy curvature rejects isotropic.
- [x] Run the competition test and verify RED.
- [x] Generate isotropic, three rotated uniaxial, two biaxial, and optional
  continuation seeds; solve and deduplicate by free energy, tail, and per-degree
  harmonic norms.
- [x] Re-solve activity for coordinate perturbations, construct the complete
  reduced Hessian from response and Euler Jacobian matrices, and record its
  rotation-invariant spectrum plus the sampled-preferred root.
- [x] Add rotation-covariance and insufficient-root tests.
- [x] Verify GREEN and commit:
  `git commit -m "feat: classify full-sphere WLC roots"`.

---

### Task 3: Equal-Multiplier Coexistence Samples

**Files:**
- Modify: `src/chromonic/chapter6_spherical_wlc.py`
- Modify: `tests/test_chapter6_spherical_wlc.py`

**Interfaces:**
- Produces: `Chapter6SphericalWLCCoexistenceResidual`, `Chapter6SphericalWLCBracketScan`, `evaluate_chapter6_spherical_wlc_coexistence_point(...)`, and `scan_chapter6_spherical_wlc_coexistence_bracket(...)`.

- [x] Write a failing coexistence-point test that independently checks
  `lambda_I=lambda_N`, `R_Pi=Pi_I-Pi_N`, `M_I<M_N`, order, and both tails.
- [x] Run the test and verify RED.
- [x] Implement isotropic-density bisection for the ordered physical multiplier,
  then evaluate the single pressure residual.
- [x] Implement a strictly monotone warm-start scan with explicit insufficient,
  interrupted, no-bracket, and adjacent-bracket statuses.
- [x] Add a test proving invalid samples cannot be skipped when forming a
  bracket.
- [x] Verify GREEN and commit:
  `git commit -m "feat: scan full-sphere WLC coexistence"`.

---

### Task 4: Pressure Root, Fractionation, And Lever Rule

**Files:**
- Modify: `src/chromonic/chapter6_spherical_wlc.py`
- Modify: `tests/test_chapter6_spherical_wlc.py`

**Interfaces:**
- Produces: `Chapter6SphericalWLCCoexistenceRoot`, `solve_chapter6_spherical_wlc_coexistence(...)`, `Chapter6SphericalWLCLengthFractionation`, `evaluate_chapter6_spherical_wlc_length_fractionation(...)`, `Chapter6SphericalWLCLeverRule`, and `evaluate_chapter6_spherical_wlc_lever_rule(...)`.

- [x] Write failing degree-4 benchmark root test against the tightly solved
  current reference `(M_I,M_N)=(1.66925449,2.26104370)`.
- [x] Run the root test and verify RED.
- [x] Bisect an adjacent pressure bracket while preserving the ordered root
  invariants and close pressure/multiplier residuals below `2e-8`.
- [x] Write failing fractionation tests: explicit `rho_n`, exact moment
  reconstruction, `mean_N/mean_I>1`, and positive nematic tail enrichment.
- [x] Implement spectral `Q_n`, phase length distributions, enrichment ratios,
  crossover, and exact tail comparison.
- [x] Write and implement lever-rule tests for endpoint, midpoint, and invalid
  parent densities.
- [x] Verify degree-8 benchmark and report degree-4-to-8 drift.
- [x] Verify GREEN and commit:
  `git commit -m "feat: solve full-sphere WLC binodal"`.

---

### Task 5: Finite Spherocylinder Evidence And Reproduction

**Files:**
- Modify: `tests/test_chapter6_spherical_wlc.py`
- Create: `scripts/check_chapter6_spherical_wlc_coexistence.py`
- Create: `research_log/2026-07-13-chapter6-spherical-wlc-coexistence.md`

**Interfaces:**
- Consumes: Tasks 1-4.
- Produces: deterministic benchmark, fractionation, and finite-geometry report.

- [x] Write a failing reproduction test for benchmark recovery, root gates,
  fractionation, lever rule, modal drift, and finite-geometry bounded status.
- [x] Verify RED because the checker is absent.
- [x] Scan at least one finite-spherocylinder parameter family. Report a root
  only after a validated adjacent bracket; otherwise report all valid pressure
  signs and the bounded no-bracket status.
- [x] Write the research log with equations, benchmark table, length law,
  finite-geometry evidence, and modal/branch claim boundaries.
- [x] Run final verification:

```bash
python -m py_compile src/chromonic/chapter6_spherical_wlc.py \
  scripts/check_chapter6_spherical_wlc_coexistence.py
pytest -q tests/test_chapter6_spherical_wlc.py
pytest -q tests/test_chapter5_wlc_infinite.py \
  tests/test_chapter6_spherical_annealed.py
PYTHONPATH=src:. python scripts/check_chapter6_spherical_wlc_coexistence.py
git diff --check
```

- [x] Request independent review of activity elimination, curvature semantics,
  pressure sign, multiplier relation, branch adjacency, length reconstruction,
  lever rule, modal claims, and finite-geometry wording.
- [x] Commit:
  `git commit -m "research: close full-sphere WLC coexistence benchmark"`.
