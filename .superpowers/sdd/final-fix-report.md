# Chapter 5 WLC modal boundary-layer final-fix report

**Status:** DONE_WITH_CONCERNS
**Date:** 2026-07-14
**Branch:** `feat/chapter5-annealed-coexistence`

## Scope and ownership

The repair modified only the explicitly owned implementation, focused tests,
checker, authoritative infinite-rigid schedule source/provenance test, design,
plan, research log, and this report. Existing unrelated dirty files were not
modified, reverted, or staged.

## Findings fixed

1. Replaced nominal recursive binary64 log sums with a 60-digit, standard-library
   `Decimal` outward interval for every spectral weight, finite omitted sum,
   finite total sum, geometric remainder, and final fraction.
2. Converted input floats exactly with `Decimal.from_float`; directed contexts
   enclose algebraic operations, and correctly rounded `Decimal.exp` values are
   widened by one Decimal ulp on each side.
3. Made pass decisions use only the certified upper fraction and fail decisions
   use only the certified lower fraction. Work or precision overlap raises or
   returns `unresolved` and cannot false-pass.
4. Made schedule status `covered`, `uncovered`, or `unresolved`. Checker
   aggregates and exits keep unresolved computation out of physical noncoverage.
5. Added independent 80-digit direct-spectrum oracles, the reported
   near-threshold regression, ordinary schedule-point interval checks, exact
   even-`l` spectrum checks, and the `(2l+1) S_l^2` weight relation.
6. Defined `CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE` once in the logical
   infinite-rigid source; the provenance fixture, checker, and focused tests
   import or derive from it.
7. Corrected the checker header, squared-L2 `eta=1e-6` (`delta=1e-3`) wording,
   interval proof assumptions, tri-state semantics, checker table, verification
   record, and claim boundary.

## RED evidence

Initial independent reproduction before production edits:

```text
PYTHONPATH=src:. python -c 'from decimal import Decimal,getcontext; from chromonic.chapter5_wlc_modal_boundary_layer import Chapter5WLCModalBoundaryLayer,certify_chapter5_wlc_modal_degree; getcontext().prec=80; alpha=Decimal(1000000); weights=[Decimal(2*l+1)*(-Decimal(l*(l+1))/(Decimal(2)*alpha)).exp() for l in range(0,20002,2)]; frac=sum(weights[1001:])/sum(weights); eta=Decimal.from_float(0.13492966076915275); cert=certify_chapter5_wlc_modal_degree(Chapter5WLCModalBoundaryLayer(1.0,1e6),float(eta),summation_absolute_tolerance=1e-30,maximum_terms=20000,maximum_degree=4000); print(f"current_required_degree={cert.required_degree}"); print(f"oracle_fraction={frac}"); print(f"eta_exact_float={eta}"); print(f"oracle_minus_eta={frac-eta}")'
current_required_degree=2000
oracle_fraction=0.13492966076915889603770782717489690199426966673191305038361973592833242776259669
eta_exact_float=0.134929660769152748311938694314449094235897064208984375
oracle_minus_eta=6.14772576913286044780775837260252292867538361973592833242776259669E-15
```

RED command after adding tests and before production edits:

```text
PYTHONPATH=src:. pytest -q tests/test_chapter5_wlc_modal_boundary_layer.py -k 'outward_interval or near_threshold or authoritative_rigid_source or nonconverged_table_row or keeps_work_exhaustion or exact_spectrum or required_degree_is_minimal or deterministic_covered_schedule_table or uncovered_table_row'
10 failed, 5 passed, 34 deselected in 1.33s
```

The failures showed: missing interval fields; `required_degree=2000` instead of
`2002`; missing authoritative schedule; missing comparison `resolved` aggregate;
old checker header; and work exhaustion reported as uncovered/nonconverged.

The first component-level enclosure run also caught an implementation-stage
defect before completion:

```text
PYTHONPATH=src:. pytest -q tests/test_chapter5_wlc_modal_boundary_layer.py -k 'outward_interval or near_threshold or insufficient_interval_precision or ordinary_schedule_points'
1 failed, 5 passed in 7.42s
```

The `l=4` lower weight exceeded the 80-digit oracle. Root cause tracing showed
that unary `-Decimal` had applied the thread-local default 28-digit context to a
60-digit directed exponent. Replacing it with exact `copy_negate()` restored the
enclosure; no test tolerance was weakened.

## GREEN and oracle evidence

Targeted GREEN after the primary repair:

```text
PYTHONPATH=src:. pytest -q tests/test_chapter5_wlc_modal_boundary_layer.py -k 'outward_interval or near_threshold or authoritative_rigid_source or nonconverged_table_row or keeps_work_exhaustion or exact_spectrum or required_degree_is_minimal or deterministic_covered_schedule_table or uncovered_table_row'
15 passed, 34 deselected in 13.59s
```

Component and precision GREEN after exact Decimal negation:

```text
PYTHONPATH=src:. pytest -q tests/test_chapter5_wlc_modal_boundary_layer.py -k 'outward_interval or near_threshold or insufficient_interval_precision or ordinary_schedule_points'
6 passed, 45 deselected in 7.54s
```

Final regression certificate:

```text
PYTHONPATH=src:. python -c 'from decimal import Decimal; from chromonic.chapter5_wlc_modal_boundary_layer import Chapter5WLCModalBoundaryLayer,evaluate_chapter5_wlc_modal_squared_l2_fraction,certify_chapter5_wlc_modal_degree; layer=Chapter5WLCModalBoundaryLayer(1.0,1e6); eta=0.13492966076915275; at_2000=evaluate_chapter5_wlc_modal_squared_l2_fraction(layer,2000,summation_absolute_tolerance=1e-30,maximum_terms=20000); cert=certify_chapter5_wlc_modal_degree(layer,eta,summation_absolute_tolerance=1e-30,maximum_terms=20000,maximum_degree=4000); print("eta",Decimal.from_float(eta)); print("L2000_lower",at_2000.certified_lower_relative_omitted_squared_l2_fraction); print("L2000_upper",at_2000.certified_upper_relative_omitted_squared_l2_fraction); print("required_degree",cert.required_degree); print("L2002_upper",cert.squared_l2_fraction.certified_upper_relative_omitted_squared_l2_fraction); print("precision",cert.squared_l2_fraction.interval_decimal_precision)'
eta 0.134929660769152748311938694314449094235897064208984375
L2000_lower 0.134929660769158896037707827174896901015196665550008895460734
L2000_upper 0.134929660769158896037707827174896902132202312611904630615854
required_degree 2002
L2002_upper 0.134390347992724892690431937261769000723823772620575037037255
precision 60
```

Final focused and adjacent tests:

```text
PYTHONPATH=src:. pytest -q tests/test_chapter5_wlc_modal_boundary_layer.py
51 passed in 8.21s

PYTHONPATH=src:. pytest -q tests/test_chapter5_wlc_modal_boundary_layer.py tests/test_chapter5_wlc_rigid_asymptotics.py tests/test_chapter5_wlc_infinite_rigid.py tests/test_chapter5_wlc_infinite_fractionation.py
73 passed in 153.21s (0:02:33)
```

Compilation:

```text
python -m py_compile src/chromonic/chapter5_wlc_modal_boundary_layer.py tests/test_chapter5_wlc_modal_boundary_layer.py scripts/check_chapter5_wlc_modal_boundary_layer.py src/chromonic/chapter5_wlc_infinite_rigid.py tests/test_chapter5_wlc_infinite_fractionation.py
exit 0
```

Checker paths:

```text
PYTHONPATH=src:. python scripts/check_chapter5_wlc_modal_boundary_layer.py --mode smoke
exit 0; smoke_required_degree=38; full_schedule=SKIPPED/NOT RUN

PYTHONPATH=src:. python scripts/check_chapter5_wlc_modal_boundary_layer.py --mode full
exit 0; nine rows covered; required degrees 14,20,24,28,34,38,46,50,60

PYTHONPATH=src:. python -c 'from scripts.check_chapter5_wlc_modal_boundary_layer import main; raise SystemExit(main(["--mode", "full"], schedule=((10.0, 12),)))'
exit 1; row status=uncovered; check=failed: uncovered=10

PYTHONPATH=src:. python -c 'from scripts.check_chapter5_wlc_modal_boundary_layer import main; raise SystemExit(main(["--mode", "full"], schedule=((10.0, 1000),), maximum_terms=100))'
exit 1; row status=unresolved; check=failed: unresolved=10
```

## Stage audits and commits

Implementation stage audit:

```text
git diff --cached --name-only
scripts/check_chapter5_wlc_modal_boundary_layer.py
src/chromonic/chapter5_wlc_infinite_rigid.py
src/chromonic/chapter5_wlc_modal_boundary_layer.py
tests/test_chapter5_wlc_infinite_fractionation.py
tests/test_chapter5_wlc_modal_boundary_layer.py

git diff --cached --check
exit 0
```

Implementation commit:

```text
3da463e fix: certify WLC modal intervals
```

Documentation stage audit:

```text
git diff --cached --name-only
docs/superpowers/plans/2026-07-13-chapter5-wlc-modal-boundary-layer.md
docs/superpowers/specs/2026-07-13-chapter5-wlc-modal-boundary-layer-design.md
research_log/2026-07-13-chapter5-wlc-modal-boundary-layer.md

git diff --cached --check
exit 0
```

Documentation commit:

```text
6b02620 docs: close WLC modal final review
```

This report is committed separately so it can record both preceding hashes; its
own commit hash is returned in the final worker response.

## Self-review

- The exact infinite fraction is enclosed as
  `N_lo/(D_hi+R_hi) <= E <= (N_hi+R_hi)/D_lo`, clamped above by one.
- The geometric remainder uses an outward upper adjacent ratio and a directed
  lower `1-r`; the monotone-ratio proof remains unchanged.
- Threshold decisions never use float or log projections. A forced eight-digit
  interval test raises `unresolved` at the near-threshold regression.
- Decimal contexts are local to each evaluation; there is no mutable global
  arithmetic context and no new dependency.
- Extreme-alpha display underflow remains representational only. Decimal bounds
  and log projections retain the certificate or return unresolved.
- The authoritative schedule is single-source within the explicitly owned
  review surface. Unrelated pre-existing files were not edited under the user's
  ownership constraint.

## Concerns

No unresolved final-review finding remains. The scientific claim is still
deliberately limited: this certifies the discrete axisymmetric leading
heat-kernel spectrum and its schedule coverage, not the approximation error to
the true WLC ODF, nonlinear binodal/observable convergence, or full-S2 modes.
Fixed 60-digit precision is a documented work choice; any threshold overlap is
reported as unresolved rather than accepted.

## Interruption status

After the user requested an immediate stop/status report, `pgrep` was unavailable
in the sandbox (`Cannot get process list`). A direct `ps` audit showed no
task-owned `pytest`, Python checker, `py_compile`, or Decimal process, so no
process was killed. Unrelated Lean and browser processes were left untouched.

No command hung. The slow completed command was:

```text
PYTHONPATH=src:. pytest -q tests/test_chapter5_wlc_modal_boundary_layer.py tests/test_chapter5_wlc_rigid_asymptotics.py tests/test_chapter5_wlc_infinite_rigid.py tests/test_chapter5_wlc_infinite_fractionation.py
73 passed in 153.21s (0:02:33)
```

The heavy million-term Decimal path was not restarted. All implementation,
focused-test, adjacent-test, checker, documentation, and prior commit evidence
remains preserved.
