# Chapter 6 WLC Arb Fixed-Mass P2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enclose the order-zero-through-four fixed-mass multiplier jet along the authoritative whitened P2 direction using Arb and an exact analytic tail beyond length 200.

**Architecture:** First extend the block-jet primitive to preserve pre-enclosed Arb matrices.  Then add an efficient coefficient-block power recurrence for the finite length sum, a geometric majorant for `n>200`, interval correction of `lambda_0`, and recursive solves for `lambda_1,...,lambda_4`.  A checker promotes only the P2 multiplier-jet flag.

**Tech Stack:** Python 3.9+ base tests, Python 3.11 rigorous environment, NumPy for authoritative WLC source construction, python-flint/Arb at 128 bits, pytest/unittest.

## Global Constraints

- Use the authoritative L60 nematic source and interaction-whitened P2 direction.
- Preserve Arb multiplier balls; never replace them by midpoints in production paths.
- Use the unit-step block jet plus coefficient convolution through `N=200`.
- Include analytic all-length mass and derivative tails for `n>200`.
- Prove the susceptibility interval is strictly positive before division.
- Require every substituted order-one-through-four mass residual to contain zero.
- Correct `lambda_0` by interval Newton if the binary64 source root is not enclosed.
- Keep all finite-tensor, angular, continuum, and terminal theorem flags false.
- Do not modify or stage unrelated dirty files.

---

### Task 1: Preserve pre-enclosed Arb coefficient blocks

**Files:**
- Modify: `src/chromonic/chapter6_wlc_arb_block_jet.py`
- Modify: `tests/test_chapter6_wlc_arb_block_jet.py`

**Interfaces:**
- Produces: `evaluate_chapter6_arb_matrix_exponential_jet_balls(coefficient_blocks, contour_length_ball, precision_bits=128)`.

- [ ] **Step 1: Write failing interval-preservation tests**

Create explicit coefficient balls with radii much larger than one ulp.  Require
the output to contain endpoint evaluations and require the reported maximum
input radius to retain the supplied radius.

- [ ] **Step 2: Verify red in the Flint environment**

```bash
PYTHONPATH=src /tmp/chromonic-arb-venv/bin/python \
  -m unittest tests.test_chapter6_wlc_arb_block_jet -v
```

- [ ] **Step 3: Implement the minimal ball-preserving evaluator**

Validate Arb matrix shapes, copy every ball into the Toeplitz matrix, apply the
Arb contour ball, exponentiate, and return the existing result type without
claim promotion.

- [ ] **Step 4: Verify both base and Flint tests**

Base tests must still import and skip optional operations; all applicable
Flint tests must pass.

### Task 2: Finite length coefficient recurrence

**Files:**
- Create: `src/chromonic/chapter6_wlc_arb_fixed_mass_p2.py`
- Create: `tests/test_chapter6_wlc_arb_fixed_mass_p2.py`

**Interfaces:**
- Produces: `Chapter6ArbFiniteLengthMassJet`.
- Produces: `evaluate_chapter6_arb_finite_length_mass_jet(unit_coefficient_blocks, activity_ball, maximum_length)`.

- [ ] **Step 1: Write failing scalar and matrix recurrence tests**

Compare the convolution recurrence with direct `exp(nT)` extraction for small
`n`, then compare scalar mass sums with closed finite geometric sums.

- [ ] **Step 2: Implement coefficient-block convolution**

Use `P_k^(n+1)=sum_j P_j^(n)E_(k-j)`, accumulate `z n P_k[0,0]`, and accumulate
the positive susceptibility `z n^2 P_0[0,0]`.

- [ ] **Step 3: Verify through order four and N=200 smoke timing**

Require finite balls, positive susceptibility, and numerical agreement with
the current midpoint scales.

### Task 3: Analytic derivative tail and lambda0 correction

**Files:**
- Modify: `src/chromonic/chapter6_wlc_arb_fixed_mass_p2.py`
- Modify: `tests/test_chapter6_wlc_arb_fixed_mass_p2.py`

**Interfaces:**
- Produces: `Chapter6ArbMassJetTail`.
- Produces: `evaluate_chapter6_arb_mass_jet_tail(...)`.
- Produces: `enclose_chapter6_arb_lambda0(...)`.

- [ ] **Step 1: Test scalar majorant coefficients through order four**

Verify `[t^k] exp(n sum_j b_j t^j)` against direct polynomial convolution and
verify the exact geometric tail sums against long high-precision sums.

- [ ] **Step 2: Implement outward row-sum matrix norms and tail moments**

Use Arb endpoint magnitudes, explicit order-four scalar coefficients, and the
existing geometric-moment formulas to bound every `n>200` mass coefficient.

- [ ] **Step 3: Implement interval-Newton lambda0 enclosure**

Use the strictly negative mass slope to correct the source multiplier until
the target mass is contained after adding the positive base tail.

### Task 4: Recursive fixed-mass P2 multiplier jet

**Files:**
- Modify: `src/chromonic/chapter6_wlc_arb_fixed_mass_p2.py`
- Modify: `tests/test_chapter6_wlc_arb_fixed_mass_p2.py`

**Interfaces:**
- Produces: `Chapter6ArbFixedMassP2Jet`.
- Produces: `evaluate_chapter6_arb_fixed_mass_p2_jet(...)`.

- [ ] **Step 1: Add failing authoritative recurrence tests**

Require the four multiplier balls to contain the midpoint feasibility values,
the susceptibility lower endpoint to be positive, and every substituted mass
coefficient to contain zero.

- [ ] **Step 2: Implement recursive quotient and substitution gates**

At each order compute the known coefficient with `lambda_k=0`, add the
symmetric length tail, divide by the all-length susceptibility, rebuild the
jet with the quotient ball, and verify zero containment.

- [ ] **Step 3: Enforce claim boundary**

Set only `p2_fixed_mass_multiplier_jet_enclosed`; retain every broader flag as
false and test that injected promotion invalidates `closed`.

### Task 5: Checker, evidence, commit, and push

**Files:**
- Create: `scripts/check_chapter6_wlc_arb_fixed_mass_p2.py`
- Create: `research_log/2026-07-18-chapter6-wlc-arb-fixed-mass-p2.md`
- Modify: `tests/test_chapter6_wlc_arb_fixed_mass_p2.py`

- [ ] **Step 1: Implement smoke/full checker gates**

Print every multiplier midpoint/radius, mass residual interval, susceptibility
interval, tail charge, timing, and claim flag.

- [ ] **Step 2: Run authoritative validation**

Run the Flint full checker, both targeted test environments, adjacent Arb and
outward-tail tests, bytecode compilation, and `git diff --check`.

- [ ] **Step 3: Record exact result and remaining P2 response task**

State whether the fixed-mass multiplier jet is enclosed without claiming the
fourth response or full tensor.

- [ ] **Step 4: Commit and push exact package files**

Commit with `feat: enclose Chapter 6 fixed-mass P2 jet` and push the current
feature branch.
