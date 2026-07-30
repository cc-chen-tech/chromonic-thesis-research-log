# Chapter 6 WLC: complete physical P2468 ball cover

## Result

The adaptive depth-5 128-bit Arb calculation has completed:

```text
evaluated checkpoint cells             = 547
initial retained boxes                 = 448
final retained leaves                  = 478
enclosed cells                         = 478
failed leaves                          = 0
remote elapsed time                    = 55893.63 s
```

Every retained leaf encloses:

1. the interval-Newton fixed-mass multiplier;
2. the aggregate-length tail;
3. the complete P2468 fourth tensor;
4. multiplier derivative tensors through fourth order;
5. both the mixed fourth-tensor and quadratic-tensor budgets.

The checker reports

```text
cover_ledger_closed                    = 1
every_retained_leaf_enclosed           = 1
aggregate_length_tail_enclosed         = 1
mixed_p8_ball_budget_positive          = 1
correlated_tensor_budget_positive      = 1
p2468_ball_tensor_tube_enclosed        = 1
```

## Quantitative margins

The worst fourth-tensor values are

```text
maximum total Frobenius upper          = 3129.08846556161
maximum pure P246 Frobenius upper      = 2023.04362514311
maximum mixed P8 Frobenius upper       = 2387.15083647401
mixed fourth target                    = 2701.73608171408
mixed target margin factor             = 1.13178272626657
```

The tight gate is the quadratic tensor:

```text
maximum quadratic eigenvalue           = 4599.18006801665
quadratic tensor ceiling               = 4600.03220401710
quadratic margin factor                = 1.00018527998205
```

The strict interval inequality closes, but only with an absolute margin of
about `0.8521`.  This is a genuine certificate and also a warning: later
extensions must not spend this quadratic margin.

## Current-code transport replay

The remote cells were evaluated at ancestor commit `86ad4a5`.  The current
branch changes only the cover summary by adding a uniform fixed-mass transport
gate.  The complete 547-record checkpoint was replayed under current commit
`5b54969`.

The replay reproduces the 478-leaf cover and reports

```text
maximum multiplier derivative bounds
  = 0.0302486239548387
  = 0.888780307183542
  = 15.3721214907968
  = 1352.84626607895

transported reduced multiplier bounds
  = 0.150341401026014
  = 0.917352795532018
  = 26.5659394817389

uniform nondecaying fourth subtotal     = 2535.16212405925
uniform remaining transverse allowance = 166.573957654836
uniform reduced-multiplier transport    = 1
```

Thus the completed cover also passes the transport gate introduced after the
remote job started.

## Reproducibility

The compressed checkpoint and run log are stored in

```text
data/processed/chapter6-p2468-depth5/
```

The artifact ledger verifies:

```text
checkpoint records                     = 547
unique bounds                          = 547
every record closed                    = 1
compressed checkpoint SHA-256          = verified
uncompressed checkpoint SHA-256        = verified
run log SHA-256                        = verified
current transport gate                 = 1
```

Run:

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_p2468_depth5_artifact.py
```

## Interpretation

The physical P2468 low-mode ball is no longer an open numerical cover.  This
removes one of the two finite-dimensional obstacles to the Chapter 6 source
theorem.

The remaining bridge is not another low-mode subdivision.  It is the
high-mode lift:

1. transport the normalized `C2/C3/C4` comparison over these 478 leaves;
2. combine it with the complete one-high P16+ theorem;
3. attach the already enclosed P122+ angular projection tail;
4. only then promote the finite-low statement to a continuum source theorem.

The new P16/P18 source-center result shows that `C2` starts near `0.003`,
whereas the admissible threshold is about `4440`.  The base-ball transport can
therefore tolerate substantial amplification, but it must remain correlated
with the fixed-mass multiplier.

## Claim boundary

Established:

- complete physical P2468 ball cover;
- all 478 retained cells and zero failed leaves;
- exact aggregate-length tail on every leaf;
- mixed and quadratic tensor budgets;
- current uniform reduced-multiplier transport gate;
- hash-verified reproducibility bundle.

Not established:

```text
finite-low plus all high modes enclosed = 0
uniform all-degree C2/C3/C4 enclosed    = 0
continuum source enclosed               = 0
continuum coercivity                     = 0
```

The completed low-mode cover is a major theorem component, not yet the final
continuum theorem.
