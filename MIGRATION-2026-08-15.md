# Canonical GitHub Migration Index - 2026-08-15

Repository: `cc-chen-tech/chromonic-thesis-research-log` (public).

## Restore on the new computer

```bash
git clone git@github.com:cc-chen-tech/chromonic-thesis-research-log.git
cd chromonic-thesis-research-log
git fetch origin '+refs/heads/*:refs/remotes/origin/*'
git branch -r --list 'origin/migration/20260815/*'
git worktree add ../chapter5-combined -b restore/chapter5-combined origin/migration/20260815/chapter5-combined-interaction-stability-2
```

Use the canonical snapshot list below when recreating other worktrees.

## Recovery notes

- This `index-2` branch supersedes `migration/20260815/index`.
- Unsuffixed snapshot branches are retained as immutable v1 history but should not be used for restoration.
- `migration/20260815/chromonic-thesis-research-log-2` is the canonical main-worktree snapshot and includes `uv.lock`.
- `migration/20260815/chapter6-pr31-gzip-replay-v2-2` preserves four conflict-marker files and 12 conflict-index stage entries. It is not semantically resolved.
- Shared `.chapter5-checkpoints` data is stored once in `migration/20260815/chapter5-analytic-binodal-2`.
- The continuum-root, gate6-degree-resolved-tail, and p20-relative-tail worktrees only had absolute local symlinks; those symlinks were excluded.
- Virtual environments, caches, egg-info, lock/pid markers, pure logs, PDF/PNG page renders, and absolute symlinks were excluded.
- Three prunable `/private/tmp` worktree registrations were not deleted; their commits remain reachable through branch history.
- Files outside this Git repository are outside this migration.

## Original local-only branches uploaded

- `backup/chapter5-degree-resolved-tail-pre-8d` `6b15377ffc3e76dba6b35001ccb634f15b652648`
- `backup/chapter5-persistence-product-pre-integration-22fce32` `22fce32a8210290cfb34070674280dd9dfee74f1`
- `backup/chapter6-followup-uncommitted-base-20260727` `eb68230aeb69c2fb3d8e85da85f898568673519c`
- `backup/chapter6-p12-support-fallback-c8f017b` `c8f017b2900066b0eb0f3e5e4ad3830460237693`
- `backup/pr29-pre-repro-fix-1498fa8` `1498fa8652ad41e11b5d462916ffdcfff56a4ccd`
- `backup/pr31-original-head-ae8ba15` `ae8ba15b6700e5a5aa81977278bab0f09a3fba67`
- `backup/pr31-stacked-pre-gzip-fix-5ff7833` `5ff7833af3a59ff3e1fee0f3f248c0c098dc14ab`
- `backup/pr36-pre-repro-fix-70cc364` `70cc3642b1ef44c05445e404d1307c442eff6646`
- `feat/chapter5-angular-error-gate` `45808c54755d476938887171671d2859d1b3bf19`
- `fix/chapter6-pr31-gzip-replay` `089620a1840d8dec2d27928f0f2e557873907f2a`
- `fix/chapter6-pr31-gzip-replay-clean` `ae8ba15b6700e5a5aa81977278bab0f09a3fba67`
- `fix/chapter6-pr31-gzip-replay-v2` `089620a1840d8dec2d27928f0f2e557873907f2a`
- `fix/chapter6-pr31-gzip-replay-v3` `95e1d6870098756a34ae8a051b77f80cc37a98e4`
- `fix/chapter6-pr31-gzip-replay-v4` `3e8a6ad555fc58e2693b0a8cd76b7f2909cd7655`
- `research/chapter5-combined-interaction-stability` `1c69f66a64176345985af9ef18e6a3cb8918c435`
- `research/chapter5-gate6-degree-resolved-tail` `f4bfc5a778c9b7f316bb39d7819167cb804a8b52`
- `review/pr12-freeze` `584d983a89b1054651a1fb62af762816da5b080c`

## Canonical migration snapshots

- `migration/20260815/chromonic-thesis-research-log-2` `8f0ac0c20e74578e61f43f394f15ca70ba5de948`
- `migration/20260815/chapter5-analytic-binodal-2` `5219867c3c96c96021857b6525db84cd1156a435`
- `migration/20260815/chapter5-combined-interaction-stability-2` `9cfc3ec3824d100a72b9432915870b0b4baf363c`
- `migration/20260815/chapter5-persistence-product-rectangle-2` `49743ccbc47a14d7be77be5036ef659ca42d9ecd`
- `migration/20260815/chapter6-all-degree-c2-hull-2` `d6c3786cdb21bd56a76390ecb251c390ea199cc2`
- `migration/20260815/chapter6-c1-provenance-manifest-2` `587cc1170074cd9951db09e787a025b3d4d808e6`
- `migration/20260815/chapter6-finite-block-taylor-source-2` `9a6ba588433a63dcf0e03fdfa2a987f12bd0490a`
- `migration/20260815/chapter6-p10-one-high-sharp-hull-2` `6dd423e10f79724aa5896f2a63baf63446ffe57e`
- `migration/20260815/chapter6-p10-p12-complete-c1-2` `7de8523ffb392391783d373fedd2434adf985f64`
- `migration/20260815/chapter6-p12-plus-one-high-2` `eca6fed66f43fc30f2defd75b055e0ffaf893d12`
- `migration/20260815/chapter6-p12-support-fallback-2` `f0a6308505aae5bf74922c9a248467bccdbc474f`
- `migration/20260815/chapter6-pr31-gzip-replay-2` `e8fe6dd3d602e21f1d7ebded7af9af237d238ea3`
- `migration/20260815/chapter6-pr31-gzip-replay-v2-2` `418fc71e2e01c0fe9c499761993a6002c096a61d`
- `migration/20260815/chapter6-schur-source-slaving` `69ab6c033c9de3aa4f4093df5bb540c03c7971ce`

Each canonical snapshot contains `.migration/20260815/<worktree>.json` with the base SHA, original status, captured path changes, exclusions, and conflict metadata.
