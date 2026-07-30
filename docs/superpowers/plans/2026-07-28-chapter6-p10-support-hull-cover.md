# Chapter 6 P10 Support-Hull Cover Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use
> superpowers:subagent-driven-development to implement this plan task by task.

**Goal:** Certify the six-group P10 exactly-one-high support-hull bound on all
478 authoritative P2468 leaves, then combine it with the independent P12+
cover without promoting any continuum or nonzero-high-base claim.

**Architecture:** Reuse the verified depth-5 P2468 source artifact and the
P10-only finite plus matched-exterior evaluation used by the single-leaf
support-hull pilot. Write one append-only JSONL record per leaf under a new
certificate ID, support deterministic modulo shards, and make replay validate
the exact 478 source keys before aggregating maxima. The pilot's P12+
companion is certified only on leaf `4.0.0.0` and must not be transported to
other leaves. After both independent artifacts are complete, combine their
actual per-leaf P10 and P12+ bounds by an outward-rounded orthogonal norm.

**Tech stack:** Python 3.12, NumPy, python-flint/Arb at 128 bits, pytest.

## Global Constraints

- Do not change the P2468 radius, target, projection split, or physics.
- Do not consume any checkpoint row carrying another certificate ID.
- Resume by exact `bounds_key`; reject missing, duplicate, foreign, or stale
  source keys during artifact replay.
- Full computation may promote only the full-P2468-ball zero-high-base P10
  exactly-one-high support-hull flag.
- Keep complete P10+ C1 false until the independent P12+ artifact is complete.
- Keep nonzero P10 base, continuum source, continuum coercivity, and
  full-sphere flags false.
- Do not modify a frozen PR head.

---

### Task 1: Resumable P10 Support-Hull Cover

**Files:**
- Create: `scripts/check_chapter6_wlc_p10_support_hull_cover.py`
- Create: `tests/test_check_chapter6_wlc_p10_support_hull_cover.py`
- Optionally modify:
  `scripts/check_chapter6_wlc_p10_support_hull_cell.py`
  and its focused test to expose a P10-only primitive result.

**Required behavior:**

1. Load exactly the 478 tasks from the verified depth-5 P2468 artifact.
2. Evaluate each task through the same six-group finite P10 and unchanged
   matched P122+ exterior calculation used by the pilot, but without passing
   or inventing a P12+ companion.
3. Store primitive and derived diagnostics under certificate ID
   `chapter6-p10-support-hull-cover-l120-p122-v1`.
4. Implement append-only checkpoints, deterministic modulo shards,
   multiprocessing, and `--shard-only` using the established P10/P12 cover
   interfaces.
5. Recompute the complete P10 sum from finite and exterior values before
   accepting each checkpoint record. Do not store or infer a P12 companion
   or combined-C1 bound in this P10-only artifact.
6. A full aggregate closes only when all 478 exact source keys occur once,
   all leaf gates pass, and every complete P10 upper lies below its ordinary
   mixed fourth-response target.
7. Smoke rows and tests must reject every broadened claim promotion.
8. Tests must cover foreign certificate rows, tampered derived values,
   shard partitioning, resume behavior, incomplete coverage, and exact claim
   boundaries.

**Verification:**

```bash
PYTHONPATH=src:. /tmp/chapter6-pr15-verify.acfcyR/bin/python -m pytest -q \
  tests/test_check_chapter6_wlc_p10_support_hull_cover.py \
  tests/test_check_chapter6_wlc_p10_support_hull_cell.py \
  tests/test_check_chapter6_wlc_p10_correlated_box.py \
  tests/test_check_chapter6_wlc_p10_leafwise_cover.py

PYTHONPATH=src:. /tmp/chapter6-pr15-verify.acfcyR/bin/python \
  scripts/check_chapter6_wlc_p10_support_hull_cover.py --mode smoke
git diff --check
```

---

### Task 2: Authoritative Five-Shard Cover and Replay Artifact

**Files:**
- Create after completion:
  `data/processed/chapter6_p10_support_hull_cover_l120_p122_v1.jsonl.gz`
- Create:
  `research_log/2026-07-28-chapter6-p10-support-hull-cover.md`
- Add an immutable-artifact replay checker and focused tests if the live
  checker does not already provide hash and exact-key verification.

**Required behavior:**

1. Run five deterministic mutually exclusive shards at one fixed SHA.
2. Preserve and resume append-only checkpoints.
3. Merge by exact `bounds_key` and reject duplicates or source-key mismatch.
4. Replay all 478 records without authoritative recomputation.
5. Record SHA-256, environment, commands, exits, maxima, worst leaf, runtime,
   and exact claim boundary.

---

### Task 3: Orthogonal P10+P12+ C1 Combination

**Files:**
- Create a combined artifact checker and focused tests.
- Create:
  `research_log/2026-07-28-chapter6-p10-plus-complete-c1.md`

**Required behavior:**

1. Verify both immutable artifacts and their exact 478 source keys.
2. Match records by `bounds_key`.
3. Compute an outward-rounded
   `sqrt(B_P10(leaf)^2 + B_P12+(leaf)^2)` for every leaf.
4. Require every combined upper below the leaf target.
5. Promote only the zero-high-base full-P2468-ball complete P10+ C1 flag.
6. Keep nonzero high base, continuum source, continuum coercivity, and
   full-sphere flags false.
