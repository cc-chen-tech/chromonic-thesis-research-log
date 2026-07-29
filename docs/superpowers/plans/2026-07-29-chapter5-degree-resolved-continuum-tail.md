# Chapter 5 Degree-Resolved Continuum Tail Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use
> `superpowers:executing-plans` and `superpowers:test-driven-development`.
> Keep one red-green-refactor cycle per checklist item and do not promote a
> later scientific flag when an earlier premise is open.

**Goal:** Replace the failed uniform full-sphere high-tail majorant by a
signed-order, degree-resolved Arb finite band plus a rigorous WLC remote-tail
bound, then certify the rotational Goldstone quotient at the Chapter 5
baseline.

**Architecture:** Reuse the exact all-length full-sphere response evaluator
and S24 stationary-source certificate.  Add a small immutable evidence layer
that binds requested degree, quadrature, source signatures, signed-order
inventory, and Arb balls.  Sum explicit response shells with directed
arithmetic.  Bound the remaining infinite sector through the WLC rotational
generator and an independently certified source-potential norm.  Combine only
through positivity/trace domination.  Treat source-rectangle transfer and the
Goldstone quotient as independent fail-closed certificates.

**Tech Stack:** Python 3.11, NumPy 2.0.2, pytest, python-flint/Arb, Markdown,
deterministic text evidence.

## Global constraints

- Work only in
  `/Users/luicy/AI/thesis/.worktrees/chapter5-gate6-degree-resolved-tail`.
- Preserve the untracked `tmp/` in the PR #21 worktree and every Chapter 6
  worktree/process.
- Base every result on `085503cb00e7b61ff47adbf16cdac1082afd391f`
  plus commits made by this plan.
- Run scientific commands with `PYTHONWARNINGS=error`.
- The exploratory degree-14/16 values are not production evidence.
- A finite explicit band is not a continuum theorem.
- The axisymmetric source-tail theorem is not silently promoted to a
  full-sphere response-order theorem.
- A no-go result advances the research record but does not complete Gate 6.

---

### Task 1: Freeze the baseline and existing checker contracts

**Files:**

- Create: `tests/test_chapter5_wlc_degree_resolved_tail_baseline.py`
- Modify only if a real regression is found:
  `src/chromonic/chapter5_wlc_arb_full_sphere_response.py`
- Modify only if a real regression is found:
  `scripts/check_chapter5_wlc_arb_full_sphere_finite.py`

**Step 1: Write the failing contract test**

Require:

- PR #21 base SHA/source signature is recorded;
- S24 and S28 evidence paths exist;
- the current production finite checker exposes degree, quadrature, Arb
  precision, signed-order inventory, source signature, and evaluator
  signature;
- asking the current hard-coded checker for degree 16 is rejected rather than
  represented by the degree-12 basis.

**Step 2: Verify RED**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONWARNINGS=error \
PYTHONPATH=src \
.venv/bin/python -m pytest -q \
  tests/test_chapter5_wlc_degree_resolved_tail_baseline.py
```

Expected: failure on the missing degree-resolved provenance interface.

**Step 3: Add the smallest compatibility/provenance adapter**

Do not change the numerical response algorithm.  Add only the metadata and
fail-closed validation needed to expose the existing finite evaluator safely.

**Step 4: Verify GREEN and regression safety**

Run the new test plus:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONWARNINGS=error \
PYTHONPATH=src \
.venv/bin/python -m pytest -q \
  tests/test_chapter5_wlc_arb_full_sphere_response.py \
  tests/test_check_chapter5_wlc_arb_full_sphere_finite.py
```

**Step 5: Commit**

```bash
git add tests/test_chapter5_wlc_degree_resolved_tail_baseline.py \
  src/chromonic/chapter5_wlc_arb_full_sphere_response.py \
  scripts/check_chapter5_wlc_arb_full_sphere_finite.py
git commit -m "test(chapter5): freeze degree-tail provenance"
```

---

### Task 2: Implement an immutable finite-shell evidence object

**Files:**

- Create: `src/chromonic/chapter5_wlc_degree_resolved_tail.py`
- Create: `tests/test_chapter5_wlc_degree_resolved_tail.py`

**Interfaces:**

```text
Chapter5WLCSignedOrderResponse
Chapter5WLCDegreeShellResponse
assemble_chapter5_wlc_degree_shell_response(...)
```

The assembler consumes already enclosed signed-order diagonal response balls.
It does not run the expensive evaluator.

**Step 1: Write failing unit tests**

Cover:

- a synthetic positive shell whose outward trace sum is known;
- complete signed orders `-l,...,+l`;
- missing, duplicate, out-of-range, and permuted orders;
- odd shell degree;
- requested/represented degree mismatch;
- insufficient quadrature;
- nonfinite/open balls;
- source/evaluator signature mismatch;
- center-only evidence marked as source-rectangle evidence.

**Step 2: Verify RED**

Run only `tests/test_chapter5_wlc_degree_resolved_tail.py` and confirm import
failure.

**Step 3: Implement the pure evidence layer**

Use frozen dataclasses and directed endpoints.  Derive all summary metadata
from the signed-order tuple.  Do not accept a caller-supplied trace total.

The object carries:

```text
shell_degree
requested_maximum_degree
represented_maximum_degree
polar_quadrature_order
azimuthal_quadrature_order
precision_bits
source_signature
evaluator_signature
signed_order_responses
center_trace_upper
source_transfer_upper
rectangle_trace_upper
quadrature_sufficient
source_rectangle_transferred
closed
status
```

**Step 4: Verify GREEN and mutation resistance**

Add tests that attempt to mutate evidence arrays/tuples and that reconstruct
metadata after JSON/text round trips.

**Step 5: Commit**

```bash
git add src/chromonic/chapter5_wlc_degree_resolved_tail.py \
  tests/test_chapter5_wlc_degree_resolved_tail.py
git commit -m "feat(chapter5): add degree-shell response evidence"
```

---

### Task 3: Productionize degree-14 and degree-16 center shells

**Files:**

- Create: `scripts/check_chapter5_wlc_degree_resolved_tail.py`
- Create: `tests/test_check_chapter5_wlc_degree_resolved_tail.py`
- Modify:
  `src/chromonic/chapter5_wlc_arb_full_sphere_response.py`

**Step 1: Write failing checker tests**

Use a small synthetic fixture for speed.  Require the checker to reject:

- duplicate/conflicting evidence markers;
- missing signed order;
- duplicated signed order;
- degree-16 with the old `32 x 96` quadrature;
- source/evaluator hash mismatch;
- inflated trace lower than the directed sum;
- `source_rectangle_transferred=true` without transfer evidence;
- `continuum_coercivity=true`.

**Step 2: Verify RED**

Run the checker tests and confirm the missing script/interface failure.

**Step 3: Parameterize the finite evaluator**

Add explicit maximum-degree and quadrature arguments.  Compute and validate
the sufficient quadrature condition from the largest polynomial/Fourier
degree actually multiplied.  Keep the degree-12 authoritative defaults
unchanged.

**Step 4: Implement center-shell extraction**

For each shell degree 14 and 16:

- evaluate all signed-order fixed-mass diagonal responses with Arb;
- assemble the shell object;
- print every signed-order upper endpoint and the directed trace upper;
- print `source_rectangle_transferred=false`;
- print `remote_tail_enclosed=false`;
- print `continuum_coercivity=false`.

The checker exits zero when the finite center-shell evidence is closed; it
does not require later continuum flags.

**Step 5: Run the production calculation**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONWARNINGS=error \
PYTHONPATH=src \
.venv/bin/python \
  scripts/check_chapter5_wlc_degree_resolved_tail.py \
  --mode full --maximum-explicit-degree 16
```

Record wall time, exact shell traces, interval radii, signatures, and exit
code.

**Step 6: Regression tests**

Run Task 1–3 tests, S28 checker, and PR #21 checker.

**Step 7: Commit**

```bash
git add src/chromonic/chapter5_wlc_arb_full_sphere_response.py \
  scripts/check_chapter5_wlc_degree_resolved_tail.py \
  tests/test_check_chapter5_wlc_degree_resolved_tail.py
git commit -m "feat(chapter5): certify explicit full-sphere shells"
```

---

### Task 4: Enclose finite shells over the S24 source rectangle

**Files:**

- Modify: `src/chromonic/chapter5_wlc_degree_resolved_tail.py`
- Create:
  `src/chromonic/chapter5_wlc_degree_shell_source_transfer.py`
- Create:
  `tests/test_chapter5_wlc_degree_shell_source_transfer.py`
- Modify: `scripts/check_chapter5_wlc_degree_resolved_tail.py`
- Modify: `tests/test_check_chapter5_wlc_degree_resolved_tail.py`

**Interfaces:**

```text
Chapter5WLCDegreeShellSourceTransfer
evaluate_chapter5_wlc_degree_shell_source_transfer(...)
```

**Step 1: Write failing synthetic transfer tests**

Use a response polynomial whose maximum occurs at a rectangle corner.  Cover:

- retained-low mixed response;
- complete-high source charge;
- positive Taylor remainder;
- missing mixed tensor;
- radius above the certified S24 rectangle;
- center-only substitution.

**Step 2: Verify RED**

Run the new transfer test and confirm the missing interface.

**Step 3: Reuse exact correlated-response tensors**

Build mixed source/shell derivatives from the existing Arb ordered-insertion
algebra.  Bound the full S24 low/high rectangle with directed arithmetic.
Do not estimate derivatives by finite differences.

If a derivative order needed for the remainder is not available, return
`source_transfer_open` with the exact missing tensor in the status.

**Step 4: Bind transfer to each shell**

The shell assembler derives

```text
rectangle_trace_upper =
    center_trace_upper + source_transfer_upper.
```

It sets `source_rectangle_transferred=true` only when every mixed tensor and
remainder premise is closed.

**Step 5: Verify production transfer**

Run the degree-14/16 checker under warnings-as-errors.  Record whether the
transfer closes or which exact tensor remains open.

**Step 6: Commit**

```bash
git add src/chromonic/chapter5_wlc_degree_resolved_tail.py \
  src/chromonic/chapter5_wlc_degree_shell_source_transfer.py \
  tests/test_chapter5_wlc_degree_shell_source_transfer.py \
  scripts/check_chapter5_wlc_degree_resolved_tail.py \
  tests/test_check_chapter5_wlc_degree_resolved_tail.py
git commit -m "feat(chapter5): transfer shell response over source rectangle"
```

---

### Task 5: Prove the remote WLC generator envelope

**Files:**

- Create: `src/chromonic/chapter5_wlc_remote_response_tail.py`
- Create: `tests/test_chapter5_wlc_remote_response_tail.py`
- Create:
  `research_log/2026-07-29-chapter5-wlc-remote-response-tail-proof.md`

**Interfaces:**

```text
Chapter5WLCRemoteGeneratorGap
Chapter5WLCRemoteResponseTail
evaluate_chapter5_wlc_remote_generator_gap(...)
evaluate_chapter5_wlc_remote_response_tail(...)
```

**Step 1: Write the mathematical proof before code**

The record must derive:

- the generator sign convention;
- the degree-`K` rotational lower bound;
- the multiplication-potential norm from S24;
- the Schur/Neumann control of paths leaving and re-entering the remote
  sector;
- the all-length geometric-resolvent factor;
- `B_fixed <= B_grand`;
- the Onsager-weighted shell envelope and analytic sum.

The record must identify every inequality as exact, interval-enclosed, or
conditional.

**Step 2: Self-review the proof**

Search specifically for:

- an omitted spectral shift;
- an uncharged cross block;
- use of axisymmetric positivity for signed perturbations;
- interchange of infinite sums without a summable majorant;
- use of the center source instead of the S24 rectangle.

Do not implement until these checks are resolved.

**Step 3: Write failing tests**

Cover:

- a diagonal synthetic generator with a known geometric tail;
- a coupled finite/remote block needing the re-entry charge;
- zero or negative gap;
- nonsummable envelope;
- inconsistent first omitted term;
- a false occupation-to-response promotion.

**Step 4: Implement pure directed arithmetic**

Keep the theorem inputs explicit.  Derive the remote total from the shell
envelope; do not accept a caller-supplied total.

**Step 5: Compare finite shells with the envelope**

At several degrees beyond 16, require the exact Arb shell upper to lie below
the analytic envelope.  This validates application, not the proof itself.

**Step 6: Commit**

```bash
git add src/chromonic/chapter5_wlc_remote_response_tail.py \
  tests/test_chapter5_wlc_remote_response_tail.py \
  research_log/2026-07-29-chapter5-wlc-remote-response-tail-proof.md
git commit -m "feat(chapter5): bound remote WLC response tail"
```

---

### Task 6: Combine explicit and remote response tails

**Files:**

- Modify: `src/chromonic/chapter5_wlc_degree_resolved_tail.py`
- Modify: `tests/test_chapter5_wlc_degree_resolved_tail.py`
- Modify: `scripts/check_chapter5_wlc_degree_resolved_tail.py`
- Modify: `tests/test_check_chapter5_wlc_degree_resolved_tail.py`

**Interfaces:**

```text
Chapter5WLCDegreeResolvedTailCertificate
certify_chapter5_wlc_degree_resolved_tail(...)
```

**Step 1: Write failing combination tests**

Cover:

- strict closure `explicit + remote < gamma`;
- equality at `gamma` fails;
- open source transfer fails;
- missing/overlapping shell inventory fails;
- gap between the explicit and remote ranges fails;
- deflated total/inflated separation fails;
- continuum claim promotion fails.

**Step 2: Implement the pure certificate**

Derive:

```text
explicit_trace_upper
remote_trace_upper
complete_high_trace_upper
nonrotational_separation_lower
```

from the child evidence.  Use outward arithmetic at every addition and
subtraction.

**Step 3: Adaptively extend the explicit band**

Run even shells until:

- the combined certificate closes; or
- a predeclared resource ceiling is reached and the checker reports the first
  open premise; or
- the remote theorem is disproved by a reproducible shell.

No cutoff may be selected after looking at an uncertified favorable value
without recording the selection rule.

**Step 4: Commit**

```bash
git add src/chromonic/chapter5_wlc_degree_resolved_tail.py \
  tests/test_chapter5_wlc_degree_resolved_tail.py \
  scripts/check_chapter5_wlc_degree_resolved_tail.py \
  tests/test_check_chapter5_wlc_degree_resolved_tail.py
git commit -m "feat(chapter5): combine degree-resolved continuum tail"
```

---

### Task 7: Certify the continuum rotational Goldstone quotient

**Files:**

- Create: `src/chromonic/chapter5_wlc_goldstone_quotient.py`
- Create: `tests/test_chapter5_wlc_goldstone_quotient.py`
- Create: `scripts/check_chapter5_wlc_goldstone_quotient.py`
- Create:
  `research_log/2026-07-29-chapter5-wlc-goldstone-quotient.md`

**Interfaces:**

```text
Chapter5WLCRotationTangentCertificate
Chapter5WLCGoldstoneQuotientCertificate
evaluate_chapter5_wlc_rotation_tangent(...)
certify_chapter5_wlc_goldstone_quotient(...)
```

**Step 1: Write failing analytic-normalization tests**

For finite harmonic polynomials, compare the coefficient formula

```text
sqrt(l(l+1)/2) h_l
```

with numerical infinitesimal rotations.  Cover both real signed-order
directions and normalization.

**Step 2: Bound the continuum tangent tail**

Use the certified stationary-source coefficient tail, including the extra
`sqrt(l(l+1)/2)` weight.  Derive the exact finite/tail angle enclosure.

**Step 3: Prove quotient transfer**

Remove exactly the two rotational directions.  Combine the tangent angle
bound with the nonrotational response-tail certificate and the finite S28
separation.  Fail closed if the angle charge exhausts the separation.

**Step 4: Checker and adversarial tests**

Reject:

- one missing rotational direction;
- a third removed direction;
- center-only tangent coefficients;
- an unbounded tangent tail;
- a nonpositive quotient separation;
- coercivity promotion without the high-tail certificate.

**Step 5: Commit**

```bash
git add src/chromonic/chapter5_wlc_goldstone_quotient.py \
  tests/test_chapter5_wlc_goldstone_quotient.py \
  scripts/check_chapter5_wlc_goldstone_quotient.py \
  research_log/2026-07-29-chapter5-wlc-goldstone-quotient.md
git commit -m "feat(chapter5): certify continuum Goldstone quotient"
```

---

### Task 8: Publish the strongest honest result

**Files:**

- Create:
  `research_log/2026-07-29-chapter5-wlc-degree-resolved-continuum-tail.md`
- Modify: `paper/chapter5-minimal/manuscript.md`
- Modify: `paper/chapter5-minimal/claim-ledger.md`
- Modify: `paper/chapter5-minimal/README.md`
- Modify: `scripts/build_chapter5_minimal_paper.py`
- Modify: `tests/test_chapter5_minimal_paper.py`

**Step 1: Write failing claim-boundary tests**

Require exact flags and wording for the strongest completed milestone.
Disallow claims about all persistence lengths, finite wavevectors,
disconnected phases, or materials.

**Step 2: Update the record and paper**

Report:

- exact shell inventory and trace bounds;
- source-transfer and remote-tail bounds;
- retained and final separation;
- Goldstone quotient status;
- every open downstream scientific boundary.

If a route remains open, state the exact missing premise.  Do not describe it
as solved.

**Step 3: Deterministic builder**

Run:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONWARNINGS=error \
PYTHONPATH=src \
.venv/bin/python scripts/build_chapter5_minimal_paper.py --check
```

**Step 4: Commit**

```bash
git add research_log/2026-07-29-chapter5-wlc-degree-resolved-continuum-tail.md \
  paper/chapter5-minimal/manuscript.md \
  paper/chapter5-minimal/claim-ledger.md \
  paper/chapter5-minimal/README.md \
  scripts/build_chapter5_minimal_paper.py \
  tests/test_chapter5_minimal_paper.py
git commit -m "paper(chapter5): record degree-resolved continuum result"
```

---

### Task 9: Verification, review, and incremental PR

**Step 1: Focused tests**

Run all new tests and every directly reused full-sphere/source test under
warnings-as-errors.

**Step 2: Authoritative checkers**

Run S24, S28, PR #21, degree-resolved tail, and Goldstone checkers.  Capture
commands, exit codes, wall times, and SHA.

**Step 3: Chapter 5 suite**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONWARNINGS=error \
PYTHONPATH=src \
.venv/bin/python -m pytest -q \
  tests/test_chapter5*.py \
  tests/test_check_chapter5*.py
```

**Step 4: Full suite**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONWARNINGS=error \
PYTHONPATH=src \
.venv/bin/python -m pytest -q
```

**Step 5: Repository checks**

Run `git diff --check`, confirm generated artifacts are deterministic, inspect
the complete GitHub diff, and verify the worktree contains no unexpected
files.

**Step 6: Independent review**

Use `superpowers:requesting-code-review`.  Fix every Critical or Important
finding with a new red-green cycle and rerun affected verification.

**Step 7: Publish**

Push without force and open an incremental draft PR based on
`research/chapter5-gate6-continuum-tail` (PR #21).  Keep it draft unless every
claim printed by its checker is supported by the frozen head SHA.

The PR body must list:

- base and head SHA;
- exact completed milestone;
- actual commands and exit results;
- scientific boundaries still open;
- whether Gate 6 and the seven-gate objective remain incomplete.
