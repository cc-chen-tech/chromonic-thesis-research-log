# Task 1 Report: Standalone Model-Boundary Contract

Status: DONE

Commit: `c136c11a32997a37e77fac0161a8d2d8e0928fa4`

## Delivered scope

- Added `paper/chapter5-minimal/model-boundary.md`, an independently readable
  contract for the homogeneous, apolar, axisymmetric WLC--Onsager model.
- Frozen baseline controls (`beta=1`, `J=0`, `d=1`, `U=0`), all-length
  annealed aggregation, the one conserved molecular-density control, and the
  isotropic/nematic binodal target.
- Explicitly excluded salt, solvent, counterions, crowding, fitted phase
  offsets, phase-selective tail penalties, spatially modulated phases, and
  material calibration; recorded the continuum-angular and global-uniqueness
  claim limits.
- Linked the boundary artifact from the minimal-paper README and claim ledger.
- Added a focused contract test for the required model language and both
  incoming links.

## TDD and verification evidence

1. RED: `python3 -m pytest -q tests/test_chapter5_model_boundary.py` failed
   with `FileNotFoundError` for the missing `model-boundary.md` and missing
   index links. The requested bare `pytest` executable is unavailable in this
   environment, so the equivalent module invocation was used.
2. GREEN: `python3 -m pytest -q tests/test_chapter5_model_boundary.py` passed:
   `2 passed in 0.03s`.
3. `git diff --check` passed with no output before commit; the cached diff
   check also passed before the commit.

The plan file at `docs/superpowers/plans/2026-07-25-chapter5-seven-gate-completion.md`
was preserved as an unrelated untracked file and was not staged or committed.

## Review-resolution evidence (2026-07-25)

Commit: `f6f19d3ed32f169ad162e26d39e954544c13f0ed`

1. RED: after adding requirements for `annealed aggregate-length` and
   `spinodal is not the binodal`, ran
   `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONWARNINGS=error PYTHONPATH=src:. python3 -m pytest -q tests/test_chapter5_model_boundary.py`.
   It failed as intended: `1 failed, 1 passed in 0.03s`, with the required
   `annealed aggregate-length` phrase absent from `model-boundary.md`.
2. GREEN: added the explicit annealed aggregate-length wording and the
   statement that the spinodal is a local-stability threshold, not the I/N
   coexistence endpoint; removed the duplicate standalone exclusion-list
   sentence while preserving every excluded mechanism in the retained list.
   The same focused command then passed: `2 passed in 0.01s`.
3. Hygiene: `git diff --check` completed with no output before the commit.
