# Chapter 6 WLC: cross-degree C2 cover strategy

## Problem

The source-center P16/P18 fixed-slot block is tiny,

```text
normalized C2(16,18) <= 0.00296183766768577,
```

while the complete multihigh reduction only requires

```text
normalized C2 < 4440.11965684677.
```

One source-adjacent P2468 box already closes at `2737.17194254382`.
The remaining question is uniform transport over the certified 478-leaf
physical P2468 ball.

## Fixed-mass susceptibility sharpening

On the first boundary leaf, the direct Schur reconstruction initially failed
because its interval recomputation of

```text
A_(lambda lambda) / rho
```

contained zero.  The enclosing P2468 cell independently certifies the same
mass susceptibility by a finite length prefix plus a positive geometric tail.
For a representative child cell,

```text
cell susceptibility / density = approximately 8 +/- 0.76
Schur resolvent enclosure      = approximately 0 +/- 26.6.
```

The intervals overlap and the cell enclosure is strictly positive.  The Schur
kernel now intersects these two independent enclosures before scalar-series
inversion.  A disjoint enclosure fails closed.  This is an enclosure
sharpening of the same scalar, not an osmotic offset or fitted denominator.

The previously failing child then completes all ten directions.  Its very
large `C2` bound is an interval-width effect rather than a denominator error.

## Rejected path-reversal optimization

Self-adjointness makes the two ordered insertion paths equal as exact
scalars.  Replacing the two interval evaluations by twice one path is
mathematically valid, but quantitatively inferior because the separately
propagated intervals have complementary dependency errors.  The
source-adjacent authoritative result changed to

```text
normalized C2 = 4898.00185671209 > 4440.11965684677
elapsed       = 334.12 s.
```

The optimization was therefore reverted.  The retained reference kernel
evaluates both noncommuting orders.

## Quadratic-only common paths

The C2 tensor needs ten anchored quadratic directions and multiplier
coefficients only through common order two.  A dedicated path now avoids the
twenty cubic directions and orders three and four used by the one-high C3
problem.  The authoritative source-adjacent result is

```text
fixed-slot Frobenius upper = 69.4317613599359
normalized C2 upper        = 2737.17191905577
target margin factor       = 1.62215592887510
elapsed                    = 419.45 s on the two-core remote host.
```

The enclosure agrees with the earlier cubic-path result
`69.4317619557390`.  The specialization clarifies the proof dependency, but
the ten Schur reconstructions remain the dominant runtime.

## Boundary-cell width experiment

For one difficult boundary child, the unrefined result is

```text
normalized C2 = 250143.480931095.
```

Keeping its center fixed and shrinking every coordinate width gives:

| Width divisor on all axes | Normalized C2 upper |
|---:|---:|
| 4 | 50.0984006640410 |
| 8 | 5.89551070767866 |
| 16 | 1.53210924760631 |

Thus there is no physical blow-up near this boundary point.  The large coarse
box value is dependency inflation in the interval jet.

Shrinking only one coordinate by four is insufficient:

| Refined coordinate | Normalized C2 upper |
|---|---:|
| P2 | 17874.6619247575 |
| P4 | 24942.6772028617 |
| P6 | 26172.8712497476 |
| P8 | 114903.672254022 |

Two coordinate pairs do close:

| Coordinates refined by four | Normalized C2 upper |
|---|---:|
| P2 and P4 | 1820.91780406055 |
| P2 and P6 | 1912.20546030501 |

This proves that a direct finite cover is computationally viable in
principle.  A uniform four-way split of two axes costs at most sixteen
subcells per retained depth-5 leaf, or about `7648` C2 cells before ball
pruning and adaptive early acceptance.  The measured two-core throughput is
approximately two difficult cells per `469` seconds, so the conservative
wall-clock estimate is about twenty-one days.  This route is a fallback
certificate, not the preferred proof.

## Correlation-preserving pre-refinement

The failed Schur transport audit confirms that direct correlated cells remain
the viable certificate.  The cover checker now supports

```text
--initial-p2-p4-divisor 4
```

which divides both the P2 and P4 intervals of every retained depth-5 leaf by
four before evaluating C2.  This produces at most sixteen children per source
leaf and removes only children disjoint from the closed physical ball.
Adaptive refinement depth is counted after this exact pre-partition.

This changes neither the covered set nor the correlated Schur formula.  It
only avoids evaluating intermediate parents already shown to fail from
interval dependency.  Relative to binary refinement through the same
two-axis partition, it removes the expensive internal-node evaluations and
should reduce the conservative direct-cover cost by nearly a factor two.  It
is a throughput optimization, not a new C2 claim.

The correlated evaluator also reuses the exactly identical ordered path in
the mass-susceptibility block:

```text
A_(lambda lambda)
 = 2 A_(ordered lambda,lambda).
```

This reduces the number of ordered lifted exponentials per common direction
from eight to seven.  The authoritative source result is numerically
unchanged,

```text
||D2 F_hk(0)||_F <= 7.51306868157898e-5,
```

so the optimization removes duplicate work without replacing the dual-path
enclosures needed for distinct high/mass insertions.

## Correct transport derivative

The existing normalized `C3` and `C4` constants count three and four high
arguments inside the fourth derivative tensor.  They do not differentiate
`C2(x)` with respect to the low-mode base point.  Source-to-ball transport of

```text
T_x(h, k, u, v)
```

requires the fifth derivative with two high and three low arguments.  Using
the existing multihigh `C3/C4` values for this step would be a category error.

The next analytic route is therefore a source-centered resolvent/Neumann
transport:

1. retain the exact fixed-mass Schur identity;
2. expand the base transfer resolvent around the authoritative source;
3. keep the two high and two low insertions correlated;
4. bound one or more inserted base perturbations by the physical operator
   radius and the uniform spectral gap;
5. sum the remaining perturbation tail geometrically.

The enormous source margin allows a deliberately conservative transport
constant, provided the Schur cancellation is retained.

## Claim boundary

Established:

- a resumable checker that reconstructs the 478 depth-5 leaves;
- a positive independent mass-susceptibility intersection in the Schur
  denominator;
- a quadratic-only ten-direction common-path implementation;
- quantitative box-width convergence at a difficult boundary point;
- two explicit refined boundary boxes below the normalized C2 target;
- a finite direct-cover fallback with an explicit cost estimate.

Not established:

```text
complete 478-leaf P16/P18 C2 cover    = 0
uniform all-high-degree C2            = 0
full P16+ multihigh sector            = 0
continuum source enclosed             = 0
continuum coercivity                   = 0
```
