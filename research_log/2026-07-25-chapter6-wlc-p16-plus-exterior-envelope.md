# Chapter 6 WLC: summable P16+ exterior envelope

## Purpose

After matching the P10, P12, and P14 sectors at the L120/P122 cutoff, the
remaining exterior problem is an infinite orthogonal sum over P16, P18, and
higher one-high directions.  Evaluating finitely many degrees does not close
that problem.  This calculation replaces the infinite scan by one normalized
marked-path constant and the analytic Onsager eigenvalue tail.

## Analytic square-summability

For even degree `l`, the whitened interaction-energy direction has
multiplication-operator norm bounded by

```text
h_l^2 = 2 d M (2l+1) (-kappa_l),
```

where `d` is the angular excluded scale, `M` is molecular density, and
`kappa_l` is the exact Onsager Legendre eigenvalue.  The exact recurrence gives

```text
-kappa_l <= l^-3.
```

Therefore `h_l = O(l^-1)` and its orthogonal square sum converges.  The
repository's existing recurrence-tail theorem encloses

```text
sum_(even l>=16) (2l+1)(-kappa_l)
```

by an explicit finite sum plus an inverse-cube remainder, without fitting an
asymptotic coefficient.

## Uniform high-block majorant

The L120/P122 marked comparison retains the low, buffer, and exterior shells.
For an arbitrary high multiplication operator of norm `h_l`, finite block
Frobenius norms are controlled by the square root of their rank.  Dividing by
`h_l` gives the degree-independent positive matrix

```text
[
  [sqrt(31), sqrt(30), sqrt(31)],
  [sqrt(30), sqrt(30), sqrt(30)],
  [sqrt(31), sqrt(30), 1       ],
].
```

The nonzero low-to-exterior entry is essential.  For P10/P12/P14 it vanishes
by Gaunt selection, but arbitrary high degree can cross that shell boundary
directly.

The marked one-high response is positive homogeneous in this matrix.  One
20-direction Arb evaluation therefore yields a normalized embedded
Frobenius constant `C_ext`, and every degree obeys

```text
E_l <= C_ext h_l.
```

Orthogonality across high degrees then gives

```text
||E_(l>=16)||_F
  <= C_ext sqrt(sum_(even l>=16) h_l^2).
```

## Authoritative result

The 128-bit Arb run reports:

```text
minimum high degree                    = 16
normalized exterior Frobenius constant = 4483.72664255716
high-generator square-sum upper        = 0.248412029829757
P16+ exterior Frobenius upper          = 2234.73195468110
mixed fourth target                    = 2701.73608171408
target margin factor                   = 1.20897545500020
exterior P16+ sector certified          = 1
elapsed time                           = 1603.39 s
```

The normalized constant is deliberately conservative because it permits
every shell coupling allowed at arbitrary degree.  The inverse-cube Onsager
tail is strong enough that the infinite orthogonal sum still remains below
the target.

## Claim boundary

Established:

- a degree-independent high-block majorant valid for every even `l>=16`;
- one source-adjacent marked P122+ response constant;
- a rigorous Onsager square-tail sum over infinitely many degrees;
- the complete exterior P16+ sector.

Not established by this run:

```text
finite L120 P16--P240 sector enclosed = 0
complete signed-plus-exterior P16+     = 0
full P2468 ball enclosed               = 0
continuum source enclosed              = 0
continuum coercivity                    = 0
```

The finite L120 high matrix vanishes identically for `l>240` by the Gaunt
triangle rule.  The remaining finite task is therefore the explicit,
finite-dimensional P16--P240 signed batch.  Once it closes, Minkowski combines
its orthogonal norm with the exterior bound above.
