# Chapter 6 all-degree C4 P122+ angular-tail certificate

## Result in one sentence

Along the authoritative finite-`P60` fixed-mass multiplier path, every
normalized four-high angular path that visits `P122+` and returns to the
projected source has C4 response at most `3082.84275750`, below the available
`43782.20959601` budget by a factor of `14.2019`; matching the multiplier to
the full continuum mass constraint remains open.

## Dimension-free normalized insertion theorem

Let `G_l` be the matrix used by the axisymmetric Legendre propagator. The
normalized high insertion is

```text
D_l = -G_l / sqrt(2l+1).
```

In the full axisymmetric `L2` space this is multiplication by `-P_l`. Hence

```text
||D_l||_(L2 -> L2) <= ||P_l||_infinity <= 1.                  (1)
```

For any orthogonal angular block projections `Q_a,Q_b`,

```text
||Q_a D_l Q_b|| <= 1.                                        (2)
```

A signed polarization sum of `k` normalized insertions therefore obeys

```text
||Q_a sum_(j=1)^k sigma_j D_(l_j) Q_b|| <= k                 (3)
```

for every pair of finite or infinite angular blocks. Equation (3), with
`k=4`, gives the uniform `3 x 3` block comparison matrix whose entries are
all `4`. It has no factor depending on block dimension or harmonic degree.

This replaces the earlier Frobenius estimate. The Frobenius route introduced
artificial factors proportional to the square root of angular block
dimension, even though the underlying multiplication operator is
contractive.

## Matched angular decomposition

The source field has nonzero coefficients only through `P60`. The extended
source used by the existing `P122+` comparison agrees exactly with the
authoritative `P60` source and multiplier; extending the audit basis only
changes the projected residual at rounding scale.

The angular comparison uses three blocks:

```text
P0--P60 | P62--P120 | P122+.
```

A marked lift counts only paths that visit the final block and return to the
`P0--P60` endpoint. Paths that leave `P0--P60` but remain entirely in the
finite `P62--P120` buffer are excluded. This distinction is essential:
marking every departure from `P60` charges finite buffer response to the
continuum tail and produces an unusable bound.

The fixed projected multiplier Taylor coefficient bounds are

```text
(0.00300915398474899,
 0.519483406096697,
 0.237719489494339,
 6.56410670280457).
```

The exact infinite-length marked resolvent gives aggregate coefficient bounds

```text
(3.48629262091701e-7,
 6.90871476707344e-4,
 3.55014576032462e-1,
 1.28399038563048e1,
 3.52726578748844e2)
```

and mass coefficient bounds

```text
(3.17716847772183e-6,
 6.35141899536223e-3,
 3.34813638585414,
 1.77786264340657e2,
 6.46432881863152e3).
```

With molecular density `2.745984325468291`, the normalized C4 tail is

```text
24 * 352.726578748844 / 2.745984325468291
    = 3082.84275749775
    < 43782.2095960076.                                      (4)
```

## Rejected estimates

Two deliberately recorded failures identify where dependency inflation
entered:

| route | normalized C4 upper | result |
|---|---:|---|
| mark every departure from `P60` | `3.9729615198e8` | rejects finite-buffer dependency |
| mark only `P122+`, Frobenius high blocks | `2.9423479655e6` | rejects dimension inflation |
| mark only `P122+`, operator blocks from (3) | `3.0828427575e3` | below target |

The successful bound is not a numerical cancellation. It follows from the
operator identity (1), finite-buffer matching, a Metzler path majorant, Arb
matrix-exponential jets, and an exact resolvent sum over all chain lengths.

## Physical meaning

For the normalized four-high sector, arbitrarily high Legendre directions do
not acquire a growing coupling merely because their matrix representation has
more entries. Their action remains bounded as multiplication by a Legendre
polynomial. The rotational diffusion gap in the `P122+` block can therefore
dominate the continuum angular return paths.

This is the first quantitative indication that the soft terminal modes seen
in the finite full-sphere Hessian need not force an uncontrolled C4
continuum response. The obstruction was partly the norm used in the proof,
not necessarily a physical high-degree instability.

## Reproduction

```bash
PYTHONPATH=src:. python \
  scripts/check_chapter6_wlc_all_degree_c4_p122_tail.py --mode smoke

PYTHONPATH=src:. python \
  scripts/check_chapter6_wlc_all_degree_c4_p122_tail.py --mode full

PYTHONPATH=src:. pytest -q \
  tests/test_chapter6_wlc_high_direction_hull.py \
  tests/test_chapter6_wlc_projection_exterior.py \
  tests/test_check_chapter6_wlc_all_degree_c4_p122_tail.py
```

Recorded authoritative run:

```text
p122_tail_normalized_c4_upper=3082.84275716128
normalized_c4_target=43782.2095960076
p122_tail_margin_factor=14.2018951483347
projected_multiplier_path_tail_enclosed=1
full_fixed_mass_multiplier_matched=0
full_p2468_ball_enclosed=0
full_p16_plus_multihigh_sector_enclosed=0
continuum_source_enclosed=0
continuum_coercivity=0
elapsed_seconds=116.03
```

The exterior field `L-infinity` bound used in the source comparison is now
formed with Arb enclosures for every binary64 coefficient, square root,
product, and sum.  This enclosure is included in the
`source_cross_block_enclosed` gate; a final binary64 `nextafter` is not used as
a substitute for termwise outward rounding.

Focused regression: `20 passed`.

Full Chapter 6 regression:

```text
1067 passed, 1 skipped, 28 subtests passed in 1414.37s
```

## Claim boundary

Established:

- the dimension-free operator block bound (1)--(3) for every normalized high
  Legendre direction;
- an exact infinite-chain-length marked resolvent bound for paths that visit
  `P122+` and return to the projected endpoint;
- closure of the `P122+` C4 angular tail along the authoritative projected
  fixed-mass multiplier path with a factor `14.2019` margin.

Not established:

- the finite matched-`P120` four-high response outside the `P60` projected
  source block;
- the correction from the projected multiplier to the multiplier satisfying
  the full continuum mass constraint;
- transport of this tail certificate over the full `P2468` source ball;
- a complete continuum source or continuum coercivity theorem;
- global stability against disconnected or spatially modulated phases.

The next mathematical step is to use the marked mass coefficient bounds to
close the scalar implicit multiplier correction, while retaining the
correlation between aggregate and mass responses.
