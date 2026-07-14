# Chapter 5 WLC Source-Resolvent Homotopy Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Decompose the certified nonlinear-WLC / matched-harmonic source-resolvent difference into exact gap, dominant-overlap, and excited-resolvent response channels.

**Architecture:** Build an exact finite-matrix differential response for `u_A`, integrate it along the no-fit affine generator homotopy with independently refined Gauss-Legendre quadrature, then bind the result to the existing nine authoritative WLC endpoints. Reuse every existing coexistence and source certificate; add no physical parameter.

**Tech Stack:** Python 3.11, NumPy, pytest, existing Chapter 5 WLC refinement, dominant-shape, harmonic-Galerkin, population-resolvent, and nonlinear/harmonic comparison APIs.

## Global Constraints

- Add no salt, solvent, counterion, crowding, fitted exponent, or fitted field parameter.
- Use `A_s=H+s(l_p A_WLC-H)` with the existing variational `alpha_var` and identical degree/quadrature provenance.
- Require at least three states and simple dominant and subdominant eigenvalues at every sampled path point.
- Use fixed Gauss-Legendre orders `24` and `48`; gate identities and quadrature refinement, not monotonicity or endpoint powers.
- Keep `L,l_p -> infinity`, asymptotic nonconvergence, and divergence claims open.
- Do not stage or revert unrelated dirty workspace files.

---

### Task 1: Exact local source-resolvent response

**Files:**
- Create: `src/chromonic/chapter5_wlc_source_resolvent_homotopy.py`
- Create: `tests/test_chapter5_wlc_source_resolvent_homotopy.py`

**Interfaces:**
- Produces `evaluate_chapter5_wlc_source_resolvent_response(generator, direction)`.
- Produces frozen `Chapter5WLCSourceResolventResponse` with read-only vectors and separate identity/spectral budgets.
- Produces `chapter5_wlc_source_resolvent_response_evidence_status(result)`.

- [x] **Step 1: Write RED direct-response tests.**

Construct deterministic symmetric `4x4` matrices with a simple top spectrum.
Assert that the returned `source_vector` equals

```python
direct = evaluate_chapter5_wlc_source_resolvent_vector(eigenvalues, eigenvectors)
assert np.allclose(result.source_vector, direct.vector)
```

and that

```python
assert np.allclose(
    result.source_vector_derivative,
    result.gap_component
    + result.overlap_component
    + result.deformation_component,
)
```

- [x] **Step 2: Run the direct tests and verify RED.**

Run:

```bash
PYTHONPATH=src:. pytest -q \
  tests/test_chapter5_wlc_source_resolvent_homotopy.py \
  -k 'direct or components'
```

Expected: collection or attribute failure because the module/API is absent.

- [x] **Step 3: Implement the exact response.**

For ascending eigenpairs of `A`, orient the dominant vector to positive source
projection and compute

```python
gaps = eigenvalues[-1] - eigenvalues[:-1]
R = (eigenvectors[:, :-1] / gaps[None, :]) @ eigenvectors[:, :-1].T
z = R[:, 0]
lambda_dot = dominant @ direction @ dominant
v_dot = R @ (direction @ dominant)
p_dot = v_dot[0]
g_dot = lambda_dot - subdominant @ direction @ subdominant
z_dot = (
    R @ ((direction - lambda_dot * np.eye(count)) @ z - p * v_dot)
    - dominant * (v_dot @ z)
)
u = gap * z / p
gap_component = (g_dot / gap) * u
overlap_component = -(p_dot / p) * u
deformation_component = (gap / p) * z_dot
```

Gate symmetry, finite inputs, three-state minimum, strict eigenvalue ordering,
dominant and subdominant gaps, source projection, orthogonality, eigenpair
residual, constrained equations for `z` and `z_dot`, and exact component sum.

- [x] **Step 4: Write and pass centered finite-difference tests.**

For steps `h=(1e-3,5e-4,2.5e-4)`, compare the analytic derivative with

```python
(u(A+hD)-u(A-hD))/(2*h)
```

and require second-order error reduction before roundoff. Add positive scaling,
scalar-shift, and eigenvector-sign invariance tests.

- [x] **Step 5: Add fail-closed evidence tests.**

Use `dataclasses.replace` to tamper with `z_dot`, each response component,
stored residuals, budgets, nonfinite arrays, finite arrays whose norms overflow,
and status labels. Require the evidence-status function to recompute and reject
each mutation.

- [x] **Step 6: Verify and commit Task 1.**

Run:

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_wlc_source_resolvent_homotopy.py
python -m py_compile src/chromonic/chapter5_wlc_source_resolvent_homotopy.py
git diff --check
```

Commit:

```bash
git add src/chromonic/chapter5_wlc_source_resolvent_homotopy.py \
  tests/test_chapter5_wlc_source_resolvent_homotopy.py
git commit -m "feat: derive WLC source resolvent response"
```

### Task 2: Refined affine-homotopy integral certificate

**Files:**
- Modify: `src/chromonic/chapter5_wlc_source_resolvent_homotopy.py`
- Modify: `tests/test_chapter5_wlc_source_resolvent_homotopy.py`

**Interfaces:**
- Consumes `evaluate_chapter5_wlc_source_resolvent_response(A_s, D)`.
- Produces `integrate_chapter5_wlc_source_resolvent_homotopy(harmonic_generator, nonlinear_generator, lower_order=24, upper_order=48)`.
- Produces frozen `Chapter5WLCSourceResolventHomotopy` and `chapter5_wlc_source_resolvent_homotopy_evidence_status(result)`.

- [x] **Step 1: Write RED path-reconstruction tests.**

For deterministic symmetric endpoint generators, require

```python
delta = result.nonlinear_vector - result.harmonic_vector
reconstructed = (
    result.gap_integral
    + result.overlap_integral
    + result.deformation_integral
)
assert np.linalg.norm(delta - reconstructed) <= result.reconstruction_tolerance
```

and require the three projection fractions to sum to one within the same
relative tolerance.

- [x] **Step 2: Run the path tests and verify RED.**

Run the path subset and confirm failure because the integration API is absent.

- [x] **Step 3: Implement fixed-order Gauss-Legendre integration.**

Map `leggauss(order)` nodes and weights from `[-1,1]` to `[0,1]`. At each node,
evaluate Task 1 and accumulate each component. Store the lower- and upper-order
integrals separately, report upper order, and compute

```text
quadrature_relative_difference
 =max_j ||I_j^(48)-I_j^(24)|| / ||Delta u||,
reconstruction_relative_defect
 =||Delta u-sum_j I_j^(48)|| / ||Delta u||.
```

Require both below the fixed `1e-10` tolerance. Record minimum dominant gap,
minimum subdominant spacing, and minimum source projection squared over both
quadrature grids.

- [x] **Step 4: Add path provenance and tampering tests.**

Require symmetric same-shape endpoint matrices, exact stored generators,
`lower_order=24`, `upper_order=48`, and positive endpoint vector gap. Recompute
the path in the evidence-status function and reject reordered orders, relabeled
generators, changed component integrals, changed projections, and overflow.

- [x] **Step 5: Run focused and adjacent tests, then commit Task 2.**

Run:

```bash
PYTHONPATH=src:. pytest -q \
  tests/test_chapter5_wlc_source_resolvent_homotopy.py \
  tests/test_chapter5_wlc_nonlinear_harmonic_resolvent.py
```

Commit:

```bash
git add src/chromonic/chapter5_wlc_source_resolvent_homotopy.py \
  tests/test_chapter5_wlc_source_resolvent_homotopy.py
git commit -m "feat: integrate WLC source resolvent homotopy"
```

### Task 3: Authoritative endpoint theorem record

**Files:**
- Create: `scripts/check_chapter5_wlc_source_resolvent_homotopy.py`
- Modify: `tests/test_chapter5_wlc_source_resolvent_homotopy.py`
- Create: `research_log/2026-07-14-chapter5-wlc-source-resolvent-homotopy.md`
- Modify: `research_log/2026-07-14-chapter5-wlc-nonlinear-harmonic-resolvent.md`
- Modify: `research_log/2026-07-14-chapter5-wlc-main-theorem-package.md`
- Modify: this plan.

**Interfaces:**
- Reuses the exact authoritative schedule and source tuple from the existing
  nonlinear/harmonic checker.
- Calls the homotopy with `H` and `l_p * propagator.generator` at each endpoint.

- [ ] **Step 1: Write RED injected checker tests.**

Cover truthful smoke, authoritative schedule object identity, exact returned row
order, every endpoint's own propagator, rigid-asymptote seed, trial
`predicted_alpha` and `alpha_var`, harmonic degree/quadrature, exact `l_p`
scaling of the nonlinear generator, local homotopy evidence recheck, truncated
or reordered rows, and claim-boundary output.

- [ ] **Step 2: Implement the smoke/full checker.**

Print exactly

```text
lp L alpha_var vector_gap projection_gap projection_overlap
projection_deformation norm_gap norm_overlap norm_deformation
reconstruction_defect quadrature_difference min_scaled_gap min_p2
```

plus asymptote, source, population, harmonic, pair, homotopy, and row statuses.
Print `uniform_homotopy_control=OPEN/NOT PROVED`. Do not gate monotonicity or an
endpoint exponent.

- [ ] **Step 3: Run real smoke/full and adjacent suites.**

Run the checker in both modes, the new tests, and the existing nonlinear,
population-resolvent, harmonic-Galerkin, dominant-shape, and infinite-rigid
adjacent suites. Record all nine rows.

- [ ] **Step 4: Write the theorem record and update the main package.**

State equations (1)-(7), the rejected Taylor route, the endpoint response table,
the finite physical conclusion, and the open uniform limit. If the certified
endpoint signs match the exploratory values, record that excited-resolvent
deformation supplies more than the net endpoint difference while gap and
overlap normalization oppose it.

- [ ] **Step 5: Request independent review and fix findings.**

Review the derivative signs, constrained `z_dot` equation, affine invariance,
quadrature refinement, endpoint provenance, and finite/asymptotic claim
boundary. Fix every Critical or Important finding and rerun all focused,
adjacent, and full gates.

- [ ] **Step 6: Commit Task 3.**

```bash
git add scripts/check_chapter5_wlc_source_resolvent_homotopy.py \
  tests/test_chapter5_wlc_source_resolvent_homotopy.py \
  research_log/2026-07-14-chapter5-wlc-source-resolvent-homotopy.md \
  research_log/2026-07-14-chapter5-wlc-nonlinear-harmonic-resolvent.md \
  research_log/2026-07-14-chapter5-wlc-main-theorem-package.md \
  docs/superpowers/plans/2026-07-14-chapter5-wlc-source-resolvent-homotopy.md
git commit -m "research: close WLC source resolvent homotopy"
```
