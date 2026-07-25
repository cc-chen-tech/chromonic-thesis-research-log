# Chapter 6 WLC: matched L120 plus P122+ sectors

## Purpose

The signed finite response and the projection-exterior response must meet at
the same angular cutoff.  The L120 source-adjacent cell supplies the finite
side.  This calculation supplies the P122-and-higher side and combines the
two without the former P62--P120 gap.

The claim remains source-adjacent: the continued L120 source has zero field
coefficients above P60.  This exact support property is consumed below, but
is not promoted to a continuum-source theorem.

## Excluded two-block route

A first rigorous comparison merged all P0--P120 modes into one protected
block and P122+ into one exterior block.  It closed algebraically but lost
the Gaunt-local shell structure.  The resulting exterior bounds were:

```text
P10 exterior upper = 59251.8172893577
P12 exterior upper = 49667.0550634569
P14 exterior upper = 42768.8822197477.
```

All three exceed the mixed fourth target `2701.73608171408`.  This is an
exclusion of that absolute two-block majorant, not evidence for physical
growth.

## Matched three-shell comparison

The useful comparison retains three shells:

```text
low       = P0--P60
buffer    = P62--P120
exterior  = P122 and higher.
```

The signed finite response still uses the complete L120 matrix.  The shell
split is retained only inside the positive exterior majorant, so paths that
enter and return from P62--P120 remain in the signed finite term.  The marked
term charges only paths that visit P122+.

The P60 source field couples an L120 state at most to P180.  Therefore the
finite P180 cross-block audit exhausts every direct finite-to-exterior source
coupling.  P182+ is controlled by the diffusion spectral bound.  The common
P2468 and high P10/P12/P14 multiplication blocks have shorter direct support.

For every one of the 20 cubic directions, the comparison uses:

- Arb-enclosed low/buffer and buffer/tail Frobenius block bounds;
- the L120 cell's own generator and multiplier displacement intervals;
- direction-specific fixed-mass multiplier coefficients;
- the exact three-shell marked-path semigroup;
- cubic tensor reconstruction from the 20 directional upper bounds.

## Authoritative result

The 128-bit Arb run reports:

```text
finite maximum degree              = 120
exterior minimum degree            = 122
retained shell count               = 3
projected spectral upper           = -0.199941991577121
buffer spectral upper              = -196.498238099118
exterior spectral upper            = -749.619501111916
base cross-norm upper              = 0.917944014834590

P10 finite upper                   = 8.65079417444810
P10 exterior upper                 = 20.9709755815973
P10 matched upper                  = 29.6217697560454
P10 target margin factor           = 91.2077875145421

P12 finite upper                   = 3.11122459381638
P12 exterior upper                 = 16.2957965801198
P12 matched upper                  = 19.4070211739362
P12 target margin factor           = 139.214362549495

P14 finite upper                   = 1.22487414144928
P14 exterior upper                 = 13.1389247842230
P14 matched upper                  = 14.3637989256723
P14 target margin factor           = 188.093421224750

every matched sector certified     = 1
elapsed time                       = 1652.39 s
```

The combined values are outward-rounded arithmetic sums of the signed finite
and positive marked exterior Frobenius bounds.

## Claim boundary

Established:

- matching finite L120 and exterior P122+ angular boundaries;
- complete signed-plus-marked P10, P12, and P14 source-adjacent sectors;
- all 20 marked cubic directions for every sector;
- exact support exhaustion for the projected L120 source;
- positive budget margins for all three sectors.

Not established:

```text
P16-and-higher degree tail summed    = 0
full P2468 ball enclosed             = 0
continuum source enclosed            = 0
continuum coercivity                 = 0
```

The next mathematical task is not another angular-cutoff refinement.  It is
a summable bound over the distinct one-high sectors P16, P18, and higher.
Those sectors are orthogonal in interaction-energy coordinates, but their
matched exterior bounds must be shown to decay fast enough before the
quadrature sum can be certified.
