# Chapter 5 Minimal Paper Package Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a readable, reproducible Chapter 5 paper package centered on flexibility-renormalized ordering, exact long-chain fractionation, and singular rigid-limit growth.

**Architecture:** A dependency-free builder runs the three existing fail-closed Chapter 5 checkers, parses their authoritative tables, and deterministically renders CSV and SVG artifacts.  A minimal Markdown manuscript and claim ledger consume only those generated artifacts and the already tracked analytic derivations.

**Tech Stack:** Python 3.11 standard library, NumPy already required by the research code, pytest, Markdown, SVG.

## Global Constraints

- Keep the main model at `beta=1`, `J=0`, `d=1`, `U=0`.
- Add no solvent, salt, counterion, crowding, fitted offset, or material fit.
- Do not copy numerical endpoints manually from research logs.
- Treat spinodal, finite-amplitude binodal, finite-modal theorem, and conditional asymptotics as distinct claim levels.
- Figures show computed endpoints and derived no-fit slopes only.
- Do not stage or revert unrelated dirty workspace files.

---

### Task 1: Authoritative output parser and deterministic SVG renderer

**Files:**
- Create: `scripts/build_chapter5_minimal_paper.py`
- Create: `tests/test_chapter5_minimal_paper.py`

**Interfaces:**
- Produces `parse_bifurcation_output(text)`.
- Produces `parse_fractionation_output(text)`.
- Produces `parse_rigid_output(text)`.
- Produces `render_paper_artifacts(spinodal, fractionation, rigid, output_root)`.
- CLI accepts `--output-root`, `--check`, and optional injected checker-output paths.

- [ ] **Step 1: Write RED parser tests.**

Use compact authoritative-format fixtures containing two rows plus required
gate lines.  Require typed row dictionaries, rejection of missing `check=passed`,
rejection of nonpositive fractionation/tail gaps, and final-degree selection
for repeated rigid endpoints.

- [ ] **Step 2: Run and verify RED.**

```bash
python -m pytest -q tests/test_chapter5_minimal_paper.py -k parse
```

Expected: import failure for the missing builder.

- [ ] **Step 3: Implement strict parsers.**

Parse only lines inside the three known table headers.  Require exact column
counts and finite floats.  Bind success to the existing fail-closed summary
lines, not subprocess exit code alone.

- [ ] **Step 4: Write RED deterministic-render tests.**

Render the compact rows twice into separate temporary roots.  Require bytewise
identical CSV/SVG files, valid `<svg` roots, all three figure captions, and no
NaN/Inf text.

- [ ] **Step 5: Implement CSV and SVG rendering.**

Use `csv.DictWriter`, XML escaping, fixed canvas/viewbox sizes, stable numeric
formatting, log-x coordinate transforms, explicit axes/legends, and no random
state or timestamps in generated files.

- [ ] **Step 6: Verify and commit Task 1.**

```bash
python -m pytest -q tests/test_chapter5_minimal_paper.py
python -m py_compile scripts/build_chapter5_minimal_paper.py
git diff --check
git add scripts/build_chapter5_minimal_paper.py \
  tests/test_chapter5_minimal_paper.py
git commit -m "feat: build deterministic Chapter 5 paper evidence"
```

### Task 2: Fresh full build and checked-in evidence

**Files:**
- Create: `paper/chapter5-minimal/data/spinodal.csv`
- Create: `paper/chapter5-minimal/data/fractionation.csv`
- Create: `paper/chapter5-minimal/data/rigid-scaling.csv`
- Create: `paper/chapter5-minimal/figures/figure1-spinodal.svg`
- Create: `paper/chapter5-minimal/figures/figure2-fractionation.svg`
- Create: `paper/chapter5-minimal/figures/figure3-rigid-scaling.svg`

- [ ] **Step 1: Run the three authoritative checkers freshly.**

The builder invokes:

```text
scripts/check_chapter5_wlc_bifurcation.py
scripts/check_chapter5_wlc_infinite_fractionation.py
scripts/check_chapter5_wlc_infinite_rigid_limit.py
```

Capture stdout only after successful fail-closed completion.

- [ ] **Step 2: Enforce production endpoint counts.**

Require exactly `8` spinodal rows, `9` final fractionation rows, and `9` final
rigid rows.  Require all fractionation relative-tail exponents and all rigid
tail gaps positive.

- [ ] **Step 3: Generate and inspect the artifacts.**

```bash
PYTHONPATH=src:. python scripts/build_chapter5_minimal_paper.py \
  --output-root paper/chapter5-minimal
```

Check SVG dimensions, labels, endpoint visibility, and text containment.

- [ ] **Step 4: Verify deterministic regeneration.**

```bash
PYTHONPATH=src:. python scripts/build_chapter5_minimal_paper.py \
  --output-root paper/chapter5-minimal --check
```

Expected: all six generated files match byte for byte.

- [ ] **Step 5: Commit Task 2.**

```bash
git add paper/chapter5-minimal/data paper/chapter5-minimal/figures
git commit -m "research: add Chapter 5 paper evidence figures"
```

### Task 3: Minimal manuscript and fixed claim ledger

**Files:**
- Create: `paper/chapter5-minimal/manuscript.md`
- Create: `paper/chapter5-minimal/claim-ledger.md`
- Create: `paper/chapter5-minimal/README.md`
- Modify: `README.md`

- [ ] **Step 1: Write the manuscript around exactly three propositions.**

Include title, abstract, model, Proposition A-C derivations, numerical protocol,
three figure captions, discussion, limitations, and references.  Keep Chapter 6
to one supporting paragraph and exclude solvent results from the central claim.

- [ ] **Step 2: Write the claim ledger.**

For every proposition list statement, claim level, analytic source, numerical
gate, established scope, and forbidden stronger interpretation.  Include the
open uniform-binodal, prefactor, continuum-angular, and material-fit claims.

- [ ] **Step 3: Write reproduction instructions.**

Document the full builder, deterministic `--check`, fast parser tests, exact
source checker commands, generated-file ownership, and expected run time.

- [ ] **Step 4: Add repository entry point.**

Update the root README with one short `Chapter 5 Minimal Paper` section linking
the manuscript and reproduction README; do not rewrite historical status.

- [ ] **Step 5: Add document-contract tests.**

Require the manuscript to contain all three proposition headings, exact central
sentence, figure links, fixed model, and forbidden-claim boundary.  Require all
referenced local files to exist.

- [ ] **Step 6: Verify and commit Task 3.**

```bash
python -m pytest -q tests/test_chapter5_minimal_paper.py
git diff --check
git add paper/chapter5-minimal README.md tests/test_chapter5_minimal_paper.py
git commit -m "docs: write Chapter 5 minimal manuscript"
```

### Task 4: Independent review, package verification, and GitHub publication

**Files:**
- Modify: manuscript or ledger only if review finds a real defect.
- Modify: this plan.

- [ ] **Step 1: Request independent reviewer audit.**

Check the three derivations, spinodal/binodal separation, exact-in-length
language, asymptotic status, figure-data consistency, citations, and forbidden
claims.  Fix every Critical or Important issue.

- [ ] **Step 2: Run final package verification.**

```bash
python -m pytest -q \
  tests/test_chapter5_minimal_paper.py \
  tests/test_chapter5_wlc_bifurcation.py \
  tests/test_chapter5_wlc_infinite_fractionation.py \
  tests/test_chapter5_wlc_infinite_rigid.py
PYTHONPATH=src:. python scripts/build_chapter5_minimal_paper.py \
  --output-root paper/chapter5-minimal --check
git diff --check
```

- [ ] **Step 3: Commit review corrections and plan closure.**

```bash
git add paper/chapter5-minimal \
  docs/superpowers/plans/2026-07-14-chapter5-minimal-paper.md
git commit -m "research: close Chapter 5 minimal paper package"
```

- [ ] **Step 4: Push the current feature branch.**

```bash
git push -u origin feat/chapter5-annealed-coexistence
```

Confirm the remote branch SHA equals local `HEAD`.  Do not claim journal
submission or merge status.
