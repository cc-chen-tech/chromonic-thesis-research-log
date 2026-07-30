# Chapter 6 WLC Outward Length-Tail Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a testable analytic ledger that charges the complete `n>200` WLC length tail against the Chapter 6 outward tensor-variation budget at `L=200, r_h=0.025`.

**Architecture:** A pure source module evaluates closed geometric moments and the fixed-mass tail inequalities.  A checker reconstructs the authoritative `L=200` Sobolev source, forms the live radius target, and enforces numerical identities and claim boundaries.  The finite `n<=200` interval problem remains explicitly open.

**Tech Stack:** Python 3, dataclasses, `math`, NumPy, pytest, existing Chapter 6 WLC source/Sobolev/tensor APIs.

## Global Constraints

- Use `L=200`, `r_h=0.025`, and `N=200` for the authoritative full row.
- Use exact geometric formulas, not a finite sum.
- Use the WLC `activity_prefactor`, not `semigroup_decay_prefactor`.
- Use global moments in `Lambda_2` and `Lambda_3`.
- Include the real fourth-order polarization factor `4^4/4!`.
- Convert fourth derivative to tensor variation by multiplying by `r_E=r_h/E`.
- Keep all theorem-promotion and interval-certification flags false.
- Do not modify or stage unrelated dirty files.

---

### Task 1: Geometric moment and tail ledger

**Files:**
- Create: `tests/test_chapter6_wlc_outward_length_tail.py`
- Create: `src/chromonic/chapter6_wlc_outward_length_tail.py`

**Interfaces:**
- Produces: `chapter6_geometric_moment_tail(ratio, first_length, order) -> float`.
- Produces: `evaluate_chapter6_wlc_outward_length_tail(...) -> Chapter6WLCOutwardLengthTail`.

- [ ] **Step 1: Write failing tests**

Test closed geometric moments against long direct sums, test the live-scale
`N=200` identities, input validation, monotonic tail decrease, and false claim
flags.

- [ ] **Step 2: Verify red**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_chapter6_wlc_outward_length_tail.py
```

Expected: collection failure because
`chromonic.chapter6_wlc_outward_length_tail` does not exist.

- [ ] **Step 3: Implement minimal source module**

Implement the geometric formulas, global multiplier bounds, diagonal fourth
derivative, polarization conversion, energy-radius conversion, remaining
allowance, validation, and closed/claim-boundary properties.

- [ ] **Step 4: Verify green**

Run the same pytest command.  Expected: all tests pass.

### Task 2: Authoritative checker

**Files:**
- Create: `scripts/check_chapter6_wlc_outward_length_tail.py`
- Modify: `tests/test_chapter6_wlc_outward_length_tail.py`

**Interfaces:**
- Consumes: the source module from Task 1 and live `L=200` Sobolev/tensor APIs.
- Produces: `Chapter6WLCOutwardLengthTailRow`, `_failed_gate`, and `main`.

- [ ] **Step 1: Add failing checker tests**

Test smoke-row acceptance, identity rejection, and rejection of each theorem or
interval promotion flag.

- [ ] **Step 2: Verify red**

Run the targeted test file and confirm failure because the checker is missing.

- [ ] **Step 3: Implement checker**

The smoke path uses deterministic live-scale constants.  The full path solves
the authoritative refinement through `L=200`, recomputes the `r_h=0.025`
neighborhood, uses the existing finite tensor diagnostic, and prints the tail
charge and remaining finite allowance.

- [ ] **Step 4: Verify checker and tests**

Run:

```bash
PYTHONPATH=src python3 scripts/check_chapter6_wlc_outward_length_tail.py --mode smoke
PYTHONPATH=src python3 scripts/check_chapter6_wlc_outward_length_tail.py --mode full
PYTHONPATH=src pytest -q tests/test_chapter6_wlc_outward_length_tail.py
```

Expected: all commands exit zero while all promotion flags print `0`.

### Task 3: Evidence and integration verification

**Files:**
- Create: `research_log/2026-07-18-chapter6-wlc-outward-length-tail.md`

**Interfaces:**
- Consumes: authoritative full-checker output.
- Produces: a derivation/result ledger and the next finite-interval target.

- [ ] **Step 1: Write research log**

Record formulas, authoritative constants, corrected activity/semigroup
distinction, tail charge, remaining budget, and explicit open claims.

- [ ] **Step 2: Run adjacent verification**

```bash
PYTHONPATH=src pytest -q \
  tests/test_chapter6_wlc_source_sobolev.py \
  tests/test_chapter6_wlc_low_tensor.py \
  tests/test_chapter6_wlc_outward_length_tail.py
```

- [ ] **Step 3: Review exact diff and claim flags**

```bash
git diff --check -- \
  docs/superpowers/specs/2026-07-18-chapter6-wlc-outward-length-tail-design.md \
  docs/superpowers/plans/2026-07-18-chapter6-wlc-outward-length-tail.md \
  src/chromonic/chapter6_wlc_outward_length_tail.py \
  scripts/check_chapter6_wlc_outward_length_tail.py \
  tests/test_chapter6_wlc_outward_length_tail.py \
  research_log/2026-07-18-chapter6-wlc-outward-length-tail.md
```

- [ ] **Step 4: Commit and push exact files**

```bash
git add <the six exact package files>
git commit -m "feat: bound Chapter 6 outward WLC length tail"
git push origin feat/chapter5-annealed-coexistence
```

- [ ] **Step 5: Advance the proof plan**

Use the remaining allowance as the target for an Arb-based interval enclosure
of finite lengths `n<=200`, with a separate high-angular-mode tail.
