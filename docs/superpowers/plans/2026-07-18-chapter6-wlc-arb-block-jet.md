# Chapter 6 WLC Arb Block-Jet Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Validate an Arb-enclosed block-Toeplitz matrix-exponential jet through order four as the arithmetic primitive for the finite `n<=200` Chapter 6 outward response.

**Architecture:** A focused module lazily loads `python-flint`, encloses every binary64 source value by at least one ulp, assembles upper block-Toeplitz generator jets, and extracts matrix-exponential coefficient blocks.  A checker proves scalar analytic identities and reports interval radii.  Fixed-mass WLC physics and angular-tail promotion remain outside this prototype.

**Tech Stack:** Python 3.9+ base package, standard library, optional `python-flint>=0.8.0` on Python 3.10+, pytest, Arb ball matrices.

## Global Constraints

- Base imports and tests must work without `python-flint`.
- The authoritative checker must fail when Arb is absent; it must not silently skip.
- Every float input is enclosed with radius at least `math.ulp(value)`.
- Support square coefficient blocks and jet orders zero through four.
- Use the upper block-Toeplitz convention from the design spec.
- Extract `(0,k)` exponential blocks as Taylor coefficients, not derivatives.
- Keep every physics, interval-completion, and theorem-promotion flag false.
- Do not modify or stage unrelated dirty files.

---

### Task 1: Optional backend and input enclosure

**Files:**
- Modify: `pyproject.toml`
- Create: `src/chromonic/chapter6_wlc_arb_block_jet.py`
- Create: `tests/test_chapter6_wlc_arb_block_jet.py`

**Interfaces:**
- Produces: `chapter6_arb_backend_available() -> bool`.
- Produces: `chapter6_enclose_binary64(value, ulps=1) -> object`.

- [ ] **Step 1: Write failing backend-independent and optional Arb tests**

Test lazy import without Arb, rejection of nonfinite/bool inputs, positive ulp
radius, and containment of the original binary64 value when Arb is present.

- [ ] **Step 2: Verify red**

```bash
PYTHONPATH=src python3 -m pytest -q tests/test_chapter6_wlc_arb_block_jet.py
```

Expected: collection failure because the source module is absent.

- [ ] **Step 3: Implement lazy backend and add rigorous extra**

Add `rigorous = ["python-flint>=0.8.0; python_version >= '3.10'"]` and implement
the two public backend helpers without importing NumPy or Flint at module load.

- [ ] **Step 4: Verify base and Arb environments**

```bash
PYTHONPATH=src python3 -m pytest -q tests/test_chapter6_wlc_arb_block_jet.py
PYTHONPATH=src /tmp/chromonic-arb-venv/bin/python \
  -m unittest tests.test_chapter6_wlc_arb_block_jet -v
```

### Task 2: Block-Toeplitz exponential jet

**Files:**
- Modify: `src/chromonic/chapter6_wlc_arb_block_jet.py`
- Modify: `tests/test_chapter6_wlc_arb_block_jet.py`

**Interfaces:**
- Produces: `Chapter6ArbMatrixExponentialJet`.
- Produces: `evaluate_chapter6_arb_matrix_exponential_jet(coefficients, contour_length, precision_bits=128)`.

- [ ] **Step 1: Add failing shape and scalar-identity tests**

Test exact upper block placement, invalid/ragged/non-square coefficients,
orders above four, scalar affine coefficients through order four, and a scalar
quadratic coefficient that distinguishes Toeplitz jets from repeated first
derivatives.

- [ ] **Step 2: Verify red**

Run the targeted base test and the Arb-enabled test.  Expected: failures for
the missing evaluator and dataclass.

- [ ] **Step 3: Implement minimal block jet**

Validate nested coefficient blocks, construct an Arb matrix of size
`(p+1)d`, apply the contour length before exponentiation, extract `(0,k)`
blocks, and report maximum input/output radii.

- [ ] **Step 4: Verify green**

Run both targeted environments.  Scalar analytic coefficient balls must
overlap every extracted coefficient and all output radii must be finite.

### Task 3: Authoritative arithmetic checker and evidence

**Files:**
- Create: `scripts/check_chapter6_wlc_arb_block_jet.py`
- Modify: `tests/test_chapter6_wlc_arb_block_jet.py`
- Create: `research_log/2026-07-18-chapter6-wlc-arb-block-jet.md`

**Interfaces:**
- Produces: `Chapter6WLCArbBlockJetRow`, `_failed_gate`, and `main`.

- [ ] **Step 1: Add failing checker-gate tests**

Require orders zero through four, input containment, scalar identity overlap,
finite interval radii, and rejection of every promoted physics claim.

- [ ] **Step 2: Implement smoke/full checker**

Smoke uses a scalar affine jet.  Full adds a scalar quadratic jet and a
noncommuting `2x2` midpoint comparison.  Both use 128-bit Arb precision and
print interval widths.

- [ ] **Step 3: Run authoritative Arb checker**

```bash
PYTHONPATH=src /tmp/chromonic-arb-venv/bin/python \
  scripts/check_chapter6_wlc_arb_block_jet.py --mode full
```

Expected: arithmetic primitive flags are one, all physics/theorem flags are
zero, and the command exits zero.

- [ ] **Step 4: Record evidence and remaining gap**

Document the block identity, interval radii, optional-backend boundary, and
the next fixed-mass multiplier-jet task.  Do not call the prototype a finite
WLC certificate.

- [ ] **Step 5: Verify, commit, and push exact files**

Run targeted tests, `git diff --check`, inspect staged claim flags, commit with
`feat: add Chapter 6 Arb block jets`, and push the current feature branch.
