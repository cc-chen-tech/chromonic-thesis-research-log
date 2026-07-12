# Chapter 5 WLC Spherical Cubic Selection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement and verify the exact tensor cubic invariant that selects the prolate-uniaxial branch from the fivefold WLC `l=2` spinodal.

**Architecture:** Add a focused tensor-invariant module that wraps the validated scalar WLC subcritical solution at the unified effective scale. Keep tensor geometry, thermodynamic coefficients, and reproduction evidence separate from existing nonlinear solvers.

**Tech Stack:** Python, NumPy, pytest, existing `chapter5_wlc_subcritical` and spherical-bifurcation modules.

## Global Constraints

- Represent the `l=2` field by a real symmetric traceless `3x3` matrix.
- Use `<w^2>=2Tr(A^2)/15` and `<w^3>=8Tr(A^3)/105` under `dOmega/(4pi)`.
- Use `A=(3sqrt(5)w_2/2)(nn-I/3)` for normalized uniaxial `sqrt(5)P2`.
- Use `B=3(pi d/16+U/5)T_222 sum_n rho_n J_n` with `T_222=2sqrt(5)/7`.
- Reuse the existing exact WLC third-order time integral and subcritical solver.
- Do not modify existing WLC propagator, residual, ODF, or linear-stability modules.

---

### Task 1: Tensor invariants

**Files:**
- Create: `src/chromonic/chapter5_wlc_spherical_subcritical.py`
- Create: `tests/test_chapter5_wlc_spherical_subcritical.py`

**Interfaces:**
- Produces: `Chapter5WLCTensorInvariants`, `chapter5_wlc_l2_tensor_invariants(A)`, and `chapter5_wlc_uniaxial_field_tensor(w_2, director)`.

- [ ] Write tests for generic rotated symmetric traceless matrices, the uniaxial mapping, the `(a,0,-a)` biaxial tensor, and invalid matrix shape/symmetry/trace.
- [ ] Verify RED because the module is absent.
- [ ] Implement validation, `Tr(A^2)`, `Tr(A^3)`, sphere moments, biaxiality `1-6Tr(A^3)^2/Tr(A^2)^3`, and inequality margin.
- [ ] Implement director normalization and equation (3).
- [ ] Verify all tensor tests pass.

### Task 2: Unified cubic state and selection

**Files:**
- Modify: `src/chromonic/chapter5_wlc_spherical_subcritical.py`
- Modify: `tests/test_chapter5_wlc_spherical_subcritical.py`

**Interfaces:**
- Consumes: `chapter5_wlc_unified_effective_excluded_volume_scale(...)` and `evaluate_chapter5_wlc_subcritical_spinodal(...)`.
- Produces: `Chapter5WLCSphericalSubcriticalState` and `evaluate_chapter5_wlc_spherical_subcritical_spinodal(...)`.

- [ ] Add tests that `U=0` reproduces the scalar state, mixed and pure-MS cases have `B>0`, and the direct formula equals the effective-scale source coefficient.
- [ ] Add a test that the tensor cubic potential along the uniaxial constructor equals `B w_2^3/3` for both field signs.
- [ ] Verify RED for the missing state API.
- [ ] Implement separated Onsager/MS gain fractions, direct `B`, tensor potential coefficient `4B/(45sqrt(5))`, and `selected_symmetry="prolate_uniaxial"`.
- [ ] Verify all spherical-subcritical tests pass.

### Task 3: Independent sphere quadrature and research evidence

**Files:**
- Modify: `tests/test_chapter5_wlc_spherical_subcritical.py`
- Create: `scripts/check_chapter5_wlc_spherical_subcritical.py`
- Create: `research_log/2026-07-14-chapter5-wlc-spherical-subcritical.md`
- Modify: `docs/superpowers/plans/2026-07-14-chapter5-wlc-spherical-subcritical.md`

**Interfaces:**
- Consumes: the tensor invariant and unified cubic APIs.
- Produces: a reproducible coefficient/selection table and bounded theory record.

- [ ] Add a direct Gauss-Legendre by azimuth sphere-quadrature test for equations (1) and (2) on a rotated generic tensor.
- [ ] Add deterministic random-tensor tests of `6Tr(A^3)^2 <= Tr(A^2)^3`.
- [ ] Create a script printing `U=(0,0.1,0.4,1.0)` states over `l_p=(3,10,100)`, gain fractions, `B`, and prolate/biaxial/oblate cubic potentials at fixed norm; fail unless every `B>0` and prolate is lowest.
- [ ] Write the research log with derivation, values, and the boundary between local cubic selection and global binodal stability.
- [ ] Run:

```bash
pytest -q tests/test_chapter5_wlc_subcritical.py \
  tests/test_chapter5_wlc_spherical_bifurcation.py \
  tests/test_chapter5_wlc_spherical_subcritical.py
PYTHONPATH=src:. python scripts/check_chapter5_wlc_spherical_subcritical.py
git diff --check -- \
  docs/superpowers/plans/2026-07-14-chapter5-wlc-spherical-subcritical.md \
  src/chromonic/chapter5_wlc_spherical_subcritical.py \
  tests/test_chapter5_wlc_spherical_subcritical.py \
  scripts/check_chapter5_wlc_spherical_subcritical.py \
  research_log/2026-07-14-chapter5-wlc-spherical-subcritical.md
```

- [ ] Run the full suite with `PYTHONPATH=src:. pytest -q`, independently review the owned files, stage only those files, and commit.
