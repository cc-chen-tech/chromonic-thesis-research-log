# Task 1 Report: Resumable P10 Support-Hull Cover

Status: complete implementation; no authoritative 478-leaf computation started.

Base commit: `3626997` on `feat/chapter6-p10-one-high-sharp-hull`.

## Scope

This task implements only the zero-P10-base, full-P2468-ball P10
exactly-one-high support-hull cover.  Each checkpoint record contains the
finite P10 upper bound, matched P122+ exterior upper bound, outwardly
recomputed complete P10 upper bound, its own mixed-fourth target, and the
primitive enclosure gates.

The cover contains no P12 companion value, no P10+P12 diagnostic, and no
combined-C1 acceptance gate.  `complete_p10_plus_c1_enclosed` remains false.
The fixed P12 pilot gate in `check_chapter6_wlc_p10_support_hull_cell.py`
continues to accept only leaf `4.0.0.0`.

## Implementation

- Added `scripts/check_chapter6_wlc_p10_support_hull_cover.py`.
  - Loads the verified 478-leaf depth-5 P2468 source artifact.
  - Uses deterministic modulo shards, `ProcessPoolExecutor`, append-only
    JSONL checkpoints, replay/resume, and `--shard-only`.
  - Evaluates each leaf through the new P10-only primitive extracted from the
    support-hull pilot checker.
  - Recomputes `nextafter(fsum(finite, exterior), +inf)` before accepting every
    stored record.
  - Requires every source key exactly once for a full aggregate; duplicate or
    extra records with this certificate prevent closure.
  - Requires each leaf's own complete P10 upper to be below that leaf's own
    ordinary mixed-fourth target.
- Refactored `scripts/check_chapter6_wlc_p10_support_hull_cell.py` to expose
  `_evaluate_p10_only_leaf`.  Its existing leaf-specific P12 pilot entry point
  and P12-conditioned gate were retained unchanged in behavior.
- Added cover tests for certificate filtering, duplicate source records,
  tampered derived values, modulo shards, shard-only CLI behavior, resume,
  incomplete coverage, and fail-closed claim boundaries.

## Verification

The required verification command completed with exit code 0:

```text
29 passed in 1.68s
```

The required smoke command completed with exit code 0.  It reports the P10
support-hull full-ball flag as `1` and all broader flags, including
`complete_p10_plus_c1_enclosed`, as `0`.

`git diff --check` completed with exit code 0.

## Self-review

- The full aggregate is not allowed to close merely because a worst-case P10
  upper is below a global minimum target.  It validates every leaf against its
  own target, then reports the minimum per-leaf margin only as a diagnostic.
- Dictionary-based checkpoint replay cannot hide duplicate raw records: raw
  certificate key counts are checked before shard or full closure.
- No full-mode invocation was run.  No 478-leaf numerical result, artifact, or
  physics conclusion is claimed by this task.

## Remaining Work

Run the authoritative sharded cover separately, merge/replay its exact
checkpoint records, and only then assess the P10 full-ball flag.  A later task
must join the resulting per-leaf P10 artifact to the per-leaf P12+ artifact;
this task deliberately does not perform that combination.
