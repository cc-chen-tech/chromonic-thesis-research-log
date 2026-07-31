# Chapter 6 Finite-Band Source Response Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Certify the uniform finite P10-P240 diagonal response, Taylor-transport the P2468 cross response on the authoritative L200 small box, and assemble a fail-closed three-block source budget.

**Architecture:** The modal artifact supplies a positive trace bound for the finite-band diagonal; its direct interval cross values remain diagnostics. A second nine-group artifact supplies the center cross and one-high/two-low tensor. The completed 478-leaf P10/P12 C1 artifact supplies the one-high/three-low Taylor remainder. A pure aggregation module owns exact coverage, outward Taylor/Schur arithmetic, and claim boundaries.

**Tech Stack:** Python 3.12, NumPy, python-flint/Arb, gzip JSONL artifacts, pytest, existing Chapter 6 checker infrastructure.

## Global Constraints

- Base all work on frozen SHA `3295310b27965e3004c4684cd7a6fb54ab3531dd`.
- Do not modify PR #34.
- Do not launch P14/P16 or another 478-leaf/high-mode grid.
- Use exactly the 116 even degrees from P10 through P240.
- Reject duplicate, missing, failed, or foreign artifact records.
- Keep `nonzero_p10_base`, `nonzero_p12_plus_base`, `continuum_source`, `continuum_coercivity`, and `full_sphere` false.
- Do not use the over-broad direct modal cross Frobenius value as the Schur cross input.

---

### Task 1: Expose Lower Matrix-Direction Derivatives

**Files:**
- Modify: `src/chromonic/chapter6_wlc_arb_matrix_direction.py`
- Test: `tests/test_chapter6_wlc_arb_matrix_direction.py`

**Interfaces:**
- Consumes: the aggregate and multiplier coefficient balls already computed through order four.
- Produces: `normalized_second_derivative_ball` and `normalized_third_derivative_ball` on `Chapter6ArbFixedMassMatrixDirectionJet`.

- [x] **Step 1: Write failing scalar-path tests**

Assert that both lower derivative balls exist, are finite, and contain zero on
the exactly affine scalar fixed-mass path for both public evaluators.

- [x] **Step 2: Run the focused test and verify failure**

Run:

```bash
PYTHONPATH=src:. /Users/luicy/AI/thesis/chromonic-thesis-research-log/.venv/bin/python \
  -m pytest -q tests/test_chapter6_wlc_arb_matrix_direction.py
```

Expected: fail because the dataclass does not expose the two fields.

- [x] **Step 3: Compute and return the lower derivatives**

For orders two and three, add the aggregate coefficient and
`rho * lambda_order`, multiply by the factorial, divide by the target density,
and include finiteness in the enclosure gate.

- [x] **Step 4: Run the focused test**

Expected: all matrix-direction tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/chromonic/chapter6_wlc_arb_matrix_direction.py \
  tests/test_chapter6_wlc_arb_matrix_direction.py
git commit -m "theory: expose fixed-mass matrix response jets"
```

### Task 2: Finite-Band Aggregation and Three-Block Algebra

**Files:**
- Create: `src/chromonic/chapter6_wlc_finite_band_source_response.py`
- Test: `tests/test_chapter6_wlc_finite_band_source_response.py`

**Interfaces:**
- Consumes: exactly one modal record for every even degree P10-P240 plus the low-box, exterior, occupation, and residual bounds.
- Produces: `Chapter6WLCFiniteBandSourceResponse` and `evaluate_chapter6_wlc_finite_band_source_response(...)`.

- [x] **Step 1: Write failing coverage and arithmetic tests**

Cover exact 116-degree acceptance, duplicate/missing/foreign rejection,
outward trace and Frobenius aggregation, positive three-block Schur closure,
and every broad false flag.

- [x] **Step 2: Run the unit test and verify import failure**

Run:

```bash
PYTHONPATH=src:. /Users/luicy/AI/thesis/chromonic-thesis-research-log/.venv/bin/python \
  -m pytest -q tests/test_chapter6_wlc_finite_band_source_response.py
```

Expected: fail because the module does not exist.

- [x] **Step 3: Implement the pure aggregation module**

Use outward binary64 operations for the modal trace, Taylor cross input,
orthogonal exterior combination, Schur determinant, and correction bounds.
Require the finite response to be below one and all source prerequisites to be
authoritative.

- [x] **Step 4: Run the unit test**

Expected: all aggregation tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/chromonic/chapter6_wlc_finite_band_source_response.py \
  tests/test_chapter6_wlc_finite_band_source_response.py
git commit -m "theory: add finite-band three-block source budget"
```

### Task 3: Resumable Modal Artifact Builder

**Files:**
- Create: `scripts/check_chapter6_wlc_finite_band_source_response.py`
- Create: `tests/test_check_chapter6_wlc_finite_band_source_response.py`
- Create: `data/processed/chapter6-finite-band-source/chapter6_finite_band_source_v1.jsonl.gz`

**Interfaces:**
- Consumes: the authoritative L200 small box, restricted Gaunt matrices, Onsager interaction weights, and exact modal degree tasks.
- Produces: one checkpoint/artifact row per degree and one authoritative replay row.

- [x] **Step 1: Write failing checker tests**

Test exact-key merge, duplicate/missing/failed/foreign rejection, smoke
boundaries, replay without recomputation, and promoted-claim failure.

- [x] **Step 2: Run checker tests and verify import failure**

Run:

```bash
PYTHONPATH=src:. /Users/luicy/AI/thesis/chromonic-thesis-research-log/.venv/bin/python \
  -m pytest -q tests/test_check_chapter6_wlc_finite_band_source_response.py
```

Expected: fail because the checker does not exist.

- [x] **Step 3: Implement source initialization and one-degree evaluation**

Build the small L200 box once. For each degree, evaluate one fixed-mass
matrix-direction second derivative. Retain the four direct correlated
one-high first responses as diagnostics only.

- [x] **Step 4: Implement resumable checkpoint and immutable replay**

Write canonical JSONL records after every completed degree. Refuse to overwrite
an incompatible checkpoint. Freeze the sorted records as gzip and record both
compressed and canonical-stream SHA256 values.

- [x] **Step 5: Run checker tests and smoke CLI**

Expected: tests pass and smoke exits zero without an authoritative claim.

- [x] **Step 6: Add exact-key shard and finalizer modes**

Two nonoverlapping degree ranges may append separate checkpoints. Finalization
must reject duplicate, missing, failed, or foreign rows across every input.

- [ ] **Step 7: Run the full resumable calculation**

Run:

```bash
PYTHONWARNINGS=error PYTHONPATH=src:. \
  /Users/luicy/AI/thesis/chromonic-thesis-research-log/.venv/bin/python \
  scripts/check_chapter6_wlc_finite_band_source_response.py \
  --mode build \
  --checkpoint tmp/chapter6_finite_band_source_v1.jsonl
```

Expected: 116 unique successful degree records.

- [ ] **Step 8: Replay the frozen artifact**

Run:

```bash
PYTHONWARNINGS=error PYTHONPATH=src:. \
  /Users/luicy/AI/thesis/chromonic-thesis-research-log/.venv/bin/python \
  scripts/check_chapter6_wlc_finite_band_source_response.py --mode full
```

Expected at this stage: exact degree coverage and the finite-band diagonal
bound. The source budget remains open until the Taylor artifact is attached.

- [ ] **Step 9: Commit**

```bash
git add scripts/check_chapter6_wlc_finite_band_source_response.py \
  tests/test_check_chapter6_wlc_finite_band_source_response.py \
  data/processed/chapter6-finite-band-source/chapter6_finite_band_source_v1.jsonl.gz
git commit -m "check: certify Chapter 6 finite-band source response"
```

### Task 4: Finite-Band Cross Taylor Artifact

**Files:**
- Create: `src/chromonic/chapter6_wlc_finite_band_cross_taylor.py`
- Create: `scripts/check_chapter6_wlc_finite_band_cross_taylor.py`
- Test: `tests/test_chapter6_wlc_finite_band_cross_taylor.py`
- Test: `tests/test_check_chapter6_wlc_finite_band_cross_taylor.py`
- Create: `data/processed/chapter6-finite-band-source/chapter6_finite_band_cross_taylor_v1.jsonl.gz`

- [x] **Step 1: Implement and test outward Taylor arithmetic**

Use `b0 + C3 R + C4 R^2 / 2`, exact nine-group coverage, and fail-closed
global claims.

- [x] **Step 2: Implement exact singleton and grouped direction responses**

Use exact signed directions for P10, P12, P14, and P16. Use group-local Cauchy
hulls for the five multi-degree groups. Reconstruct the center
one-high/two-low tensor from the exact ten-direction quadratic frame.

- [x] **Step 3: Attach the authoritative 478-leaf C1 remainder**

Replay P10/P12 C1 and require its source fingerprint to match. Keep every
nonzero-high-base and continuum flag false.

- [ ] **Step 4: Run the resumable nine-group calculation and replay**

- [ ] **Step 5: Feed only the Taylor cross upper into the Schur assessment**

The direct modal cross remains printed as a diagnostic and cannot certify the
source budget.

### Task 5: Research Log and Claim Boundary

**Files:**
- Create: `research_log/2026-07-31-chapter6-finite-band-source-response.md`
- Modify: `papers/chapter5-wlc-minimal/claim-ledger.json`
- Modify: `papers/chapter5-wlc-minimal/manuscript.md`

**Interfaces:**
- Consumes: the authoritative artifact replay.
- Produces: one supporting theorem with an explicit nonzero-high-base transport remainder.

- [ ] **Step 1: Record the modal theorem and three-block budget**

State the exact degree coverage, artifact hashes, diagonal/cross bounds,
Schur correction, and the zero-high-correction-base limitation.

- [ ] **Step 2: Add one bounded supporting claim**

Do not modify Chapter 5 coexistence values or promote continuum source,
coercivity, or full-sphere stability.

- [ ] **Step 3: Run claim-boundary and paper tests**

Record any pre-existing Chapter 5 deterministic artifact drift without
regenerating unrelated data.

- [ ] **Step 4: Commit**

```bash
git add research_log/2026-07-31-chapter6-finite-band-source-response.md \
  papers/chapter5-wlc-minimal/claim-ledger.json \
  papers/chapter5-wlc-minimal/manuscript.md
git commit -m "docs: record finite-band source response boundary"
```

### Task 6: Clean-Head Verification and Draft PR

**Files:**
- Verify only.

**Interfaces:**
- Consumes: the frozen feature SHA.
- Produces: clean-checkout evidence and a bounded draft PR if every gate passes.

- [ ] **Step 1: Run focused tests and authoritative replay**

- [ ] **Step 2: Run the complete Chapter 6 regression**

- [ ] **Step 3: Run paper/ledger checks and `git diff --check`**

- [ ] **Step 4: Re-run focused tests and replay from a detached clean checkout**

- [ ] **Step 5: Push and open a draft PR**

The PR body must state that nonzero-high-base transport, continuum source,
continuum coercivity, and full-sphere stability remain open.
