# Chapter 5/6 Stable Onsager Spectrum Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the unstable monomial-moment Onsager spectrum with its exact stable formula and regenerate every Chapter 6 L20/L40/L60 source and shifted-occupation production claim.

**Architecture:** The common ODF module becomes the sole numerical authority for the half-range Onsager spectrum.  The Chapter 6 theorem helper keeps its strict positive-even interface but delegates to that primitive.  A separate fail-closed checker regenerates sources, lifted residuals, and shifted-occupation rows so the spectrum repair cannot be mistaken for continuum certification.

**Tech Stack:** Python 3.9, `math.lgamma`, NumPy, pytest, existing annealed WLC continuation and shifted-occupation modules.

## Global Constraints

- Preserve the dirty worktree and stage only files named by each task.
- Keep `kappa_0=pi/4`, odd modes zero, and the existing public input validation.
- Use the authoritative fixed-density source controls `beta J=0.3`, `d=0.7`, `u=0.4`, `l_p=10`.
- Regenerate continuation degrees `12,16,20,24,32,40,48,60`.
- Require the corrected production crossing to remain L20 noncontractive and L40/L60 contractive.
- Keep `low_projection_certified`, `reference_transfer_enclosed`, `source_specific_p2_certified`, `continuum_source_enclosed`, and `continuum_coercivity` false.
- Do not create a pull request; push the existing branch as the deliverable.

---

### Task 1: Canonical Stable Spectrum

**Files:**
- Modify: `src/chromonic/odf.py`
- Modify: `src/chromonic/chapter6_terminal_theorem.py`
- Create: `tests/test_chapter6_wlc_spectrum_rebaseline.py`
- Modify: `docs/superpowers/plans/2026-07-18-chapter5-6-stable-onsager-spectrum.md`

**Interfaces:**
- Preserves: `onsager_legendre_eigenvalue(degree: int) -> float`.
- Preserves: `chapter6_onsager_even_eigenvalue_closed_form(degree: int) -> float`.
- Establishes: one canonical log-gamma evaluation for every even degree.

- [x] **Step 1: Write failing high-degree spectrum tests**

Test `kappa_0=pi/4`, odd modes zero, exact low constants, negativity through
degree 4000, the recurrence

```text
kappa_(2n)/kappa_(2n-2)
 = (2n-3)(2n-1)/[4n(n+1)],
```

and explicit degree-40/60/80 values from the independent log-gamma formula.
Require the Chapter 6 helper to equal the canonical primitive exactly for
degrees 2 through 400.

- [x] **Step 2: Run the focused tests and observe RED**

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_spectrum_rebaseline.py -k spectrum
```

The degree-40/60/80 tests must fail against the current monomial conversion.

- [x] **Step 3: Implement the canonical log-gamma formula**

In `odf.py`, preserve the existing type/range checks, return `pi/4` at
degree zero, zero on odd degree, and evaluate equation (2) of the design for
positive even degree.  In `chapter6_terminal_theorem.py`, retain
`_positive_even_degree` and return the canonical ODF value.

- [x] **Step 4: Run focused and adjacent spectrum tests**

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_spectrum_rebaseline.py \
  tests/test_odf.py \
  tests/test_chapter5_wlc.py \
  tests/test_chapter6_terminal_theorem.py
```

- [x] **Step 5: Commit the stable primitive**

```bash
git add src/chromonic/odf.py \
  src/chromonic/chapter6_terminal_theorem.py \
  tests/test_chapter6_wlc_spectrum_rebaseline.py \
  docs/superpowers/plans/2026-07-18-chapter5-6-stable-onsager-spectrum.md
git commit -m "fix: stabilize the Onsager Legendre spectrum"
```

---

### Task 2: Authoritative Source Rebaseline

**Files:**
- Create: `scripts/check_chapter6_wlc_spectrum_rebaseline.py`
- Modify: `tests/test_chapter6_wlc_spectrum_rebaseline.py`
- Modify: `docs/superpowers/plans/2026-07-18-chapter5-6-stable-onsager-spectrum.md`

**Interfaces:**
- Produces: `Chapter6WLCSpectrumRebaselineRow`.
- Produces: smoke L60 and full L20/L40/L60 checker schedules.
- Consumes: authoritative roots from the shifted-occupation checker and source lifts at `80,100,120`.

- [x] **Step 1: Write failing row and checker tests**

Construct a formula-consistent synthetic row and inject failures in high-degree
negativity, recurrence error, root convergence, root residual, lift schedule,
lift residual decay, source-tail identity, shifted cap identity, expected
L20/L40/L60 crossing, and each continuum claim flag.  Require a smoke checker
to reject every injected corruption with a named first-failure gate.

- [x] **Step 2: Run checker tests and observe RED**

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_spectrum_rebaseline.py -k checker
```

Collection must fail because the checker module is absent.

- [x] **Step 3: Implement authoritative regeneration**

Regenerate roots through `12,16,20,24,32,40,48,60`.  For each production
degree evaluate the source tail, the finest shifted occupation at transfer
degree `L+60`, and the contraction threshold.  At L60 evaluate source lifts
`80,100,120`; require every high-field residual below `1e-6` and the final
residual no larger than the first plus `1e-10`.

The row stores:

```text
maximum_degree, root_max_abs_residual, order_parameter,
maximum_spectrum_relative_error, maximum_recurrence_error,
lift_degrees, lift_high_residuals,
source_linf_tail_bound, shifted_cap, contraction_threshold,
contraction_ratio, and all five claim flags.
```

- [x] **Step 4: Implement fail-closed production gates**

Require roots below `1e-8`, all tested high eigenvalues negative, maximum
formula relative error below `5e-12`, recurrence error below `5e-13`, the
L60 lift gate above, L20 contraction above one, and L40/L60 contractions below
one.  Print corrected row values and all five false claim flags.

- [x] **Step 5: Run smoke/full checker and tests**

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 \
  scripts/check_chapter6_wlc_spectrum_rebaseline.py --mode smoke
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 \
  scripts/check_chapter6_wlc_spectrum_rebaseline.py --mode full
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_spectrum_rebaseline.py
```

- [x] **Step 6: Commit the rebaseline checker**

```bash
git add scripts/check_chapter6_wlc_spectrum_rebaseline.py \
  tests/test_chapter6_wlc_spectrum_rebaseline.py \
  docs/superpowers/plans/2026-07-18-chapter5-6-stable-onsager-spectrum.md
git commit -m "test: rebaseline Chapter 6 WLC sources"
```

---

### Task 3: Corrected Record and Push

**Files:**
- Create: `research_log/2026-07-18-chapter5-6-stable-onsager-spectrum.md`
- Modify: `docs/superpowers/plans/2026-07-18-chapter5-6-stable-onsager-spectrum.md`

**Interfaces:**
- Consumes: full rebaseline checker and shifted-occupation checker outputs.
- Produces: corrected spectrum table, source-lift table, production crossing, and next-proof routing.

- [x] **Step 1: Record the defect and corrected evidence**

State equations (1)-(3), the catastrophic-cancellation mechanism, old versus
corrected high-degree values, regenerated L20/L40/L60 roots and contraction
rows, L60 lift residuals, and the unchanged five-flag claim boundary.  Mark
the earlier shifted-occupation production table as finite evidence that has
now been numerically superseded by this corrected table.

- [x] **Step 2: Run adjacent regressions**

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_spectrum_rebaseline.py \
  tests/test_chapter6_wlc_shifted_occupation.py \
  tests/test_chapter6_wlc_source_tail.py \
  tests/test_chapter6_terminal_theorem.py \
  tests/test_chapter5_wlc_infinite.py
```

- [x] **Step 3: Commit the corrected theorem record**

```bash
git add research_log/2026-07-18-chapter5-6-stable-onsager-spectrum.md \
  docs/superpowers/plans/2026-07-18-chapter5-6-stable-onsager-spectrum.md
git commit -m "docs: record stable Onsager spectrum rebaseline"
```

- [x] **Step 4: Push and verify**

```bash
git push origin feat/chapter5-annealed-coexistence
```

Verify local and remote SHAs match, no pull request exists, package paths are
clean, and unrelated pre-existing dirty paths remain untouched.
