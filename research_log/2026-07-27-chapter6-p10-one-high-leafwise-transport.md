# Chapter 6 P10 one-high transport over the P2468 ball

## Result

The direct P10 one-high obstruction has been enclosed over every retained
leaf of the physical `P2468` ball:

```text
source leaves                                = 478
enclosed leaves                              = 478
failed leaves                                = 0
maximum finite L120 P10 upper                = 2116.55725012599
maximum P122+ exterior P10 upper             =   48.9149936170135
maximum leafwise combined P10 upper          = 2159.00036622478
mixed fourth-tensor target                   = 2701.73608171408
target margin factor                         =    1.25138287328701
worst combined leaf                          = 4.0.0.0
minimum projected spectral gap               =    0.176772956602113
```

Therefore

```text
full P2468 ball P10 one-high enclosed        = 1
nonzero P10 coordinate ball enclosed         = 0
continuum source enclosed                    = 0
continuum coercivity                         = 0
```

This closes the fourth-response sector with one P10 insertion and three
correlated low-mode directions at every admissible nonzero `P2468` base
field. It does not yet close the sectors with two, three, or four P10
insertions.

## Mathematical enclosure

Let

```text
T_10(f) = D_10 D_f^3 F,
```

where `f` is a unit direction in the four-dimensional `P2468` space. The
exact anchored cubic frame contains twenty normalized directions. For each
low-mode leaf, its fixed-mass generator coefficient families are divided
into two exhaustive groups:

```text
G_0 = directions with zero P8 coordinate,
G_1 = directions with nonzero P8 coordinate.
```

Each group contains ten directions. For `g = 0,1`, an entrywise Arb hull
`B_g` is formed from all four Taylor coefficient matrices of every path in
`G_g`. The checker verifies entry by entry that every original family is
contained in its hull.

The correlated one-high response is then evaluated once on each `B_g`.
Because the matrix exponential, resolvent series, fixed-mass correction, and
output extraction are all evaluated by inclusion-preserving Arb operations,
the resulting interval contains the response of every exact path in that
group.

If `M_d` is the group bound assigned to frame direction `d`, the exact
rational inverse of the cubic frame gives component bounds of the form

```text
|T_alpha| <= sum_d |A_(alpha,d)| M_d ||d||^3.
```

The symmetric cubic Frobenius norm is reconstructed with the exact
multi-index multiplicities. A fixed P10 slot can occupy four positions in
the symmetric fourth tensor, so the embedded fourth-tensor Frobenius upper
is twice the cubic upper.

The finite `L120` value and the matched `P122+` exterior value are added on
the same leaf before any maximum is taken. Thus the final `2159.00036622478`
bound does not combine incompatible extrema from different leaves.

## Why two hulls are needed

A single hull containing all twenty common paths is rigorous but too coarse
on leaf `4.0.0.0`:

```text
single-hull finite P10 upper                 = 3175.17659975724
single-hull combined P10 upper               = 3217.61971585604
target                                       = 2701.73608171408
```

Splitting only by the presence of `P8` reduces the finite bound to
`2116.55725012599`. No fitted parameter or changed physical domain is used;
the gain comes from retaining one discrete structural correlation in the
exact cubic frame.

The exact twenty-direction calculation on the same leaf gives a much smaller
finite value, about `9.4664`. The two-hull certificate is intentionally less
sharp, but it is sufficiently strong and reduces the per-leaf P10 response
work from twenty nonlinear interval evaluations to two.

## Distributed verification

The 478 tasks were partitioned deterministically by their source-artifact
order:

```text
local shards 1--7                           = 418 leaves
remote shard 0                              =  60 leaves
total                                       = 478 leaves
```

Every shard used certificate id
`chapter6-p10-one-high-leafwise-cover-l120-p122-v3` and exited with
`status=closed`. A separate remote one-leaf pilot and the final remote shard
produced bit-identical values for every recorded numerical field on their
overlap.

After merging, the checkpoint contained 478 unique source keys and exactly
the 478 keys in the certified depth-5 `P2468` artifact. A zero-recomputation
replay returned

```text
source_leaf_count                            = 478
enclosed_leaf_count                          = 478
failed_leaf_count                            = 0
check                                        = passed
```

## Claim boundary and next target

Established:

- the finite `L120` P10 one-high response over the full `P2468` base ball;
- the matched `P122+` angular projection exterior on every leaf;
- the leafwise combined budget below the mixed fourth-tensor target.

Not established:

- a base field with nonzero P10 coordinate;
- the P10 two-high, three-high, and four-high sectors;
- a continuum source theorem or continuum coercivity;
- a full-sphere, non-axisymmetric orientation theorem.

The next finite obstruction is the P10 two-high quadratic sector over the
same 478 low-mode leaves. It should reuse the existing correlated two-high
Schur jet and exact quadratic frame, then be combined with the remaining
three-high and four-high P10 sectors before any finite-low source claim is
promoted.

## Reproduction

```bash
PYTHONPATH=src:. .venv/bin/python \
  scripts/check_chapter6_wlc_p10_leafwise_cover.py \
  --mode full \
  --workers 1 \
  --checkpoint \
  data/processed/chapter6-p10-one-high-leafwise/chapter6_p10_one_high_leafwise_v3.jsonl.gz
```
