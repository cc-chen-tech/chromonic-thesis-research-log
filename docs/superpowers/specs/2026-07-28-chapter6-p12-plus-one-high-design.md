# Chapter 6 P12+ One-High Sector Design

## Goal

Close the exactly-one-high part of the axisymmetric fixed-mass fourth
response over every certified `P2468` leaf:

```text
T_1 = D^4 F[h_l,u_1,u_2,u_3],
```

where `l` ranges over every even degree at least 12 and the three remaining
directions lie in the `P2468` low space.

This is the missing `C1` companion to the already certified low-only block,
the leafwise P10 one-high block, and the P10+ `C2/C3/C4` multihigh ledger.
It is not by itself a continuum source or continuum coercivity theorem.

## Mathematical Decomposition

Use the `L60` source projection and its matched `P122+` internal-state
exterior comparison. Split the high insertion degree into two disjoint
orthogonal sets:

```text
finite high band:  l = 12,14,...,120,
degree tail:       l = 122,124,...
```

For every finite-band degree, the existing correlated Arb cell supplies the
signed finite-projection bound `F_l`. The matched marked-path comparison
supplies the internal-state exterior bound `E_l`. Thus

```text
B_l = F_l + E_l.
```

Different Legendre degrees are orthogonal in interaction-energy coordinates,
so the finite-band sector satisfies

```text
B_finite = sqrt(sum_(l=12,14,...,120) B_l^2).
```

For insertion degree `l >= 122`, the direct `L60` projected multiplication
matrix vanishes by the Gaunt triangle rule. A degree-independent normalized
three-shell block majorant gives

```text
E_l <= C_tail h_l,
h_l^2 = 2 d M (2l+1)(-kappa_l).
```

The exact Onsager recurrence tail then gives

```text
B_tail <= C_tail sqrt(sum_(even l>=122) h_l^2).
```

The degree sets are disjoint, hence the complete sector uses the orthogonal
combination

```text
B_P12+ = sqrt(B_finite^2 + B_tail^2).
```

Every square, sum, and square root is rounded upward.

## Components

### Orthogonal sector ledger

Add `src/chromonic/chapter6_wlc_one_high_envelope.py`.

It accepts the finite degree list, matched finite-band bounds, the analytic
degree-tail bound, the mixed fourth-response target, and explicit enclosure
flags. It validates exact coverage of `P12--P120`, computes the outward
orthogonal norm, and closes only the P12+ one-high sector.

### General matched-degree helper

The private matched-cell evaluator already supports a sequence of high
directions but restricts validation to P10/P12/P14. Generalize that validator
to the existing direct-degree domain `P10--P240`. Keep the public checker
default and its claim boundary unchanged.

### Leaf evaluator

Add `scripts/check_chapter6_wlc_p12_plus_one_high_cell.py`.

For one certified P2468 leaf it:

1. evaluates the common Arb cell once;
2. evaluates grouped-hull finite responses for P12 through P120;
3. evaluates matched internal-state exterior responses for the same degrees;
4. evaluates one normalized exterior marker for insertion degrees P122+;
5. combines the disjoint degree sectors with the orthogonal ledger.

The smoke row is framework evidence only. The full row requires
`python-flint`.

### Resumable cover

Add `scripts/check_chapter6_wlc_p12_plus_one_high_cover.py`.

It loads exactly the 478 verified depth-5 P2468 leaves, supports deterministic
shards and append-only JSONL checkpoints, rejects stale certificate IDs, and
fails if any leaf is missing or open. The global row reports the worst
complete P12+ one-high bound and its leaf.

## Fail-Closed Boundary

The cell and cover must leave all broader flags false:

```text
nonzero_high_base_enclosed = 0
continuum_source_enclosed  = 0
continuum_coercivity       = 0
full_sphere_enclosed       = 0
```

No result from this package may be described as arbitrary-orientation
stability. If the P12+ one-high sector exceeds the target on any leaf, the
cover remains open and records the failing leaf rather than changing the
physical radius or fitting a decay law.

## Verification

Required before any authoritative computation:

1. red-green tests for degree-domain validation;
2. red-green tests for exact finite-band coverage and outward orthogonal
   combination;
3. smoke cell and cover tests, including broad-claim rejection;
4. regression tests for the existing P10/P12/P14 checker.

The first authoritative milestone is a single worst-candidate leaf pilot.
Only after it closes should the 478-leaf run be sharded locally and remotely.

