# Chapter 6 P2468 Slice Response Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Certify the finite-angular P2468-restricted response and quantify its conditional Schur budget on a smaller zero-high-base slice, while keeping angular-transport, nonzero-high-base, and continuum claims false.

**Architecture:** Export the fixed-mass second and third derivatives from each exact directional jet, reconstruct the finite-angular L60 source-center P2468 quadratic and cubic tensors with exact frames, and combine them with the matching immutable 478-leaf P2468 fourth-tensor artifact through a Taylor bound. Compare that restricted low response with the L200 residual/high-response Schur target only as a conditional scalar budget, while exposing finite-angular transport and nonzero-high-base transport as explicit false gates.

**Tech Stack:** Python 3.12, NumPy, python-flint Arb intervals, pytest, immutable JSONL/gzip certificate artifacts.

## Global Constraints

- Base the work on merged Chapter 6 integration SHA `129cf312dc225c518775508d2ebaf4b9dde0e147`.
- Do not launch P14/P16 or any new angular grid.
- Do not recompute or overwrite existing 478-leaf P10/P12/P2468 checkpoints.
- Keep `finite_angular_transport_certified`, `nonzero_p10_base`, `nonzero_p12_plus_base`, `nonzero_high_base_transport`, `continuum_source`, `continuum_coercivity`, and `full_sphere` false.
- The positive claim is restricted to the axisymmetric P2468 slice at zero high-mode base.

---

### Task 1: Export the exact fixed-mass second and third derivatives

**Files:**
- Modify: `src/chromonic/chapter6_wlc_arb_fixed_mass_p2.py`
- Modify: `tests/test_chapter6_wlc_arb_directional_jet.py`

**Interfaces:**
- Consumes: `Chapter6ArbFixedMassDirectionJet.finite_aggregate_coefficient_balls`, `aggregate_coefficient_tail_bounds`, `multiplier_coefficient_balls`, and `target_molecular_density_ball`.
- Produces: `normalized_second_derivative_ball` and
  `normalized_third_derivative_ball`.

- [x] **Step 1: Write a failing coefficient-identity test**

Add a test that reconstructs

```python
6 * (aggregate_coefficient_3 + rho * lambda_coefficient_3) / rho
```

from the stored Arb coefficient balls and requires overlap with
`normalized_third_derivative_ball`.

- [x] **Step 2: Verify the test fails for the missing field**

Run:

```bash
PYTHONWARNINGS=error .venv/bin/python -m pytest -q \
  tests/test_chapter6_wlc_arb_directional_jet.py
```

Expected: failure because `normalized_third_derivative_ball` is absent.

- [x] **Step 3: Export the third derivative**

Compute the transformed third coefficient beside the existing fourth
coefficient and add the normalized Arb ball to the immutable result dataclass.

- [x] **Step 4: Verify the directional-jet tests pass**

Run the command from Step 2 and require exit code zero.

- [x] **Step 5: Replace the finite-difference center response**

Reconstruct the L60 P2468 quadratic tensor from the exact 10-direction frame
and use its Arb Frobenius upper as `a0`. Include the box predictor at second
and third order and test overlap with the source-center jet.

- [x] **Step 6: Make the scalar Schur chain outward-rounded**

Recompute the Taylor sum, positive-form cross response, Schur inverse, and
working-radius ceiling at 100 decimal digits. Convert upper and lower
quantities outward and require an explicit fail-closed arithmetic gate.

### Task 2: Extend the immutable P2468 artifact audit

**Files:**
- Modify: `scripts/check_chapter6_wlc_p2468_depth5_artifact.py`
- Modify: `tests/test_check_chapter6_wlc_p2468_depth5_artifact.py`

**Interfaces:**
- Consumes: the existing signed depth-5 log and its verified SHA256.
- Produces: `Chapter6WLCP2468Depth5ArtifactRow.maximum_total_frobenius_upper`.

- [x] **Step 1: Write a failing artifact-field test**

Require the audited row to report the logged value
`3129.08846556161` and require `_failed_gate` to reject a nonpositive
replacement.

- [x] **Step 2: Verify the test fails for the missing field**

Run:

```bash
PYTHONWARNINGS=error .venv/bin/python -m pytest -q \
  tests/test_check_chapter6_wlc_p2468_depth5_artifact.py
```

- [x] **Step 3: Parse and fail-close the total Frobenius bound**

Add the field to the row, parse it from the already-hashed log, include it in
the finite-positive gate, and print it in the checker output.

- [x] **Step 4: Verify the artifact tests pass**

Run the command from Step 2 and require exit code zero.

### Task 3: Add the restricted Taylor-Schur theorem

**Files:**
- Create: `src/chromonic/chapter6_wlc_p2468_slice_response.py`
- Create: `tests/test_chapter6_wlc_p2468_slice_response.py`

**Interfaces:**
- Consumes: center restricted response `a0`, cubic Frobenius bound `C3`,
  uniform fourth Frobenius bound `C4`, radius `R`, high response `d`, and
  pure-high residual `y`.
- Produces:
  `evaluate_chapter6_wlc_p2468_slice_response_bound(...) -> Chapter6WLCP2468SliceResponseBound`.

- [x] **Step 1: Write failing algebra and claim-boundary tests**

Test

```text
a(R) = a0 + C3 R + C4 R^2 / 2,
b(R) = sqrt(a(R) d),
```

and require the existing Schur correction to be below `R`. Also require all
nonzero-high-base and continuum flags to remain false.

- [x] **Step 2: Verify the tests fail because the module is absent**

Run:

```bash
PYTHONWARNINGS=error .venv/bin/python -m pytest -q \
  tests/test_chapter6_wlc_p2468_slice_response.py
```

- [x] **Step 3: Implement the minimal theorem object**

Validate finite positive inputs, require `R` not to exceed the certified
P2468 artifact radius, evaluate the Taylor charges, call the existing Schur
bound, and close only the zero-high-base slice result.

- [x] **Step 4: Verify the theorem tests pass**

Run the command from Step 2 and require exit code zero.

### Task 4: Build the authoritative source certificate and ledger

**Files:**
- Create: `scripts/check_chapter6_wlc_p2468_slice_response.py`
- Create: `tests/test_check_chapter6_wlc_p2468_slice_response.py`
- Create: `research_log/2026-07-31-chapter6-p2468-slice-response.md`

**Interfaces:**
- Consumes: the L60 finite-angular low-tensor root, exact 20-direction P2468
  cubic frame, immutable P2468 depth-5 artifact, separate L200 small-radius
  occupation bound and Sobolev source residual, and Task 3 theorem.
- Produces: one smoke/full checker with a fail-closed row and a research ledger
  that states the exact claim boundary.

- [x] **Step 1: Write failing smoke-row and tamper tests**

Require the recorded source values, the Taylor response bound below the Schur
ceiling, the correction below `R=0.0045`, and rejection of every promoted
broad claim.

- [x] **Step 2: Verify the checker tests fail because the checker is absent**

Run:

```bash
PYTHONWARNINGS=error .venv/bin/python -m pytest -q \
  tests/test_check_chapter6_wlc_p2468_slice_response.py
```

- [x] **Step 3: Implement smoke and full evaluation**

The full mode must recompute the L60 finite-angular source-center cubic tensor
with Arb, audit the matching immutable 478-leaf artifact without leaf
recomputation, recompute the separate L200 smaller-ball occupation bound, and
keep their unproved angular-transport bridge false.

- [x] **Step 4: Document the theorem and missing bridge**

State that the result certifies the finite-angular P2468 restricted Hessian
and only a conditional Schur budget on the zero-high-base slice. State that
L60-to-L200 angular transport is not proved and that the correction has a
nonzero high component, so slice invariance and continuum source closure
remain open.

- [x] **Step 5: Run focused and authoritative verification**

Run:

```bash
PYTHONWARNINGS=error .venv/bin/python -m pytest -q \
  tests/test_chapter6_wlc_arb_directional_jet.py \
  tests/test_check_chapter6_wlc_p2468_depth5_artifact.py \
  tests/test_chapter6_wlc_p2468_slice_response.py \
  tests/test_check_chapter6_wlc_p2468_slice_response.py

PYTHONWARNINGS=error PYTHONPATH=src:. .venv/bin/python \
  scripts/check_chapter6_wlc_p2468_slice_response.py --mode full

git diff --check
```

- [x] **Step 7: Run the complete Chapter 6 regression after final review fixes**

Run:

```bash
PYTHONWARNINGS=error .venv/bin/python -m pytest -q \
  tests/test_chapter6*.py tests/test_check_chapter6*.py
```

Require zero failures before committing or opening a PR.
