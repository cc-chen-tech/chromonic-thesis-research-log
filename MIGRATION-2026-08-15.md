# GitHub Migration Index - 2026-08-15

Repository: `cc-chen-tech/chromonic-thesis-research-log` (public).

## Restore on the new computer

```bash
git clone git@github.com:cc-chen-tech/chromonic-thesis-research-log.git
cd chromonic-thesis-research-log
git fetch origin '+refs/heads/*:refs/remotes/origin/*'
git branch -r --list 'origin/migration/20260815/*'
git worktree add ../chapter5-combined -b restore/chapter5-combined origin/migration/20260815/chapter5-combined-interaction-stability
```

Create additional worktrees by replacing the final remote branch and destination name.

## Important recovery notes

- `migration/20260815/chromonic-thesis-research-log-2` is the canonical main-worktree snapshot and includes `uv.lock`.
- `migration/20260815/chromonic-thesis-research-log` is superseded because its first capture accidentally excluded `uv.lock`.
- `migration/20260815/chapter6-pr31-gzip-replay-v2` intentionally preserves four conflict-marker files plus conflict-index metadata. It is a migration snapshot, not a resolved branch.
- Shared `.chapter5-checkpoints` data is stored once in `migration/20260815/chapter5-analytic-binodal`.
- The continuum-root, gate6-degree-resolved-tail, and p20-relative-tail worktrees only had absolute local symlinks; those symlinks were excluded.
- Virtual environments, caches, egg-info, lock/pid markers, pure logs, PDF/PNG page renders, and absolute symlinks were excluded.
- Three prunable `/private/tmp` worktree registrations were not deleted; their commits remain reachable through branch history.
- Ordinary files outside this Git repository, including the thesis PDF and sibling archive directories, are outside this migration.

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

## Migration snapshot branches

- `migration/20260815/chapter5-analytic-binodal` `e3656ebcd375549f80b85881f500c8bd2aa3ef17`
- `migration/20260815/chapter5-combined-interaction-stability` `5bc5632c8e020afb1e6609881dae97bbb131a2f1`
- `migration/20260815/chapter5-persistence-product-rectangle` `ed8f22dafbaa656da71300a22498add57de456f9`
- `migration/20260815/chapter6-all-degree-c2-hull` `d411eafe0de5e57f1e0cea5e2e4ab3d2b5283044`
- `migration/20260815/chapter6-c1-provenance-manifest` `a2d3e563394fd1c9e76b0870dbc309972b6067a8`
- `migration/20260815/chapter6-finite-block-taylor-source` `f80377e3bfd033803ccb00434e6b329c0596ae92`
- `migration/20260815/chapter6-p10-one-high-sharp-hull` `7e498557e24128e54bde8761dfa295accd6d6206`
- `migration/20260815/chapter6-p10-p12-complete-c1` `3bc08e9ae24e0733e307a4a3d07627403f8eeed3`
- `migration/20260815/chapter6-p12-plus-one-high` `af60edf058171f8b75c363d267ff5c5ff03fb129`
- `migration/20260815/chapter6-p12-support-fallback` `391fb4b7cb2b5d00678c5e287f18892bd0c3d717`
- `migration/20260815/chapter6-pr31-gzip-replay` `c9dca822fec1cef5dc5a90d617f268dfb779c08b`
- `migration/20260815/chapter6-pr31-gzip-replay-v2` `ac25af5cd9d67795c784c9d6f874333fe48b5972`
- `migration/20260815/chapter6-schur-source-slaving` `69ab6c033c9de3aa4f4093df5bb540c03c7971ce`
- `migration/20260815/chromonic-thesis-research-log` `cddd358793d4b16839c9b1e702c6b964624073fd`
- `migration/20260815/chromonic-thesis-research-log-2` `8f0ac0c20e74578e61f43f394f15ca70ba5de948`

Each snapshot commit contains `.migration/20260815/<worktree>.json` with the original path, branch, base SHA, status, included paths, excluded paths, and conflict metadata.
