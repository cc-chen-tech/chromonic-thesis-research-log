# Chapter 6 Finite-Band Source Response Design

## Goal

Certify the missing finite `P10` through `P240` diagonal and P2468 cross
responses on the authoritative L200 small low-coordinate box, then state the
result as one explicit input to a future nonzero-high-base continuum-source
theorem.

## Scope

This package is restricted to the axisymmetric annealed-WLC source at fixed
molecular density. It reuses:

- the authoritative L200 source and symmetric P2468 box of coordinate radius
  `0.0045 / 16`;
- the all-length fixed-mass matrix-direction jet;
- the all-length correlated one-high first-response identity;
- the certified P242+ exterior cross response;
- the continuum occupation response for the P242+ tail.

It does not add angular orders to the physical model, launch another 478-leaf
cover, or vary a nonzero P10/P12 perturbation base.

## Correct Block Decomposition

The source argument must use three orthogonal perturbation sectors:

```text
L = P2, P4, P6, P8
M = P10, P12, ..., P240
H = P242, P244, ...
```

The occupation number `0.00437167343111419` bounds the omitted continuum tail
and cannot be assigned to `M`. The finite band therefore needs its own
diagonal response bound `d_M` as well as its low cross bound `b_LM`.

## Approaches Considered

### 1. Reuse the center finite-difference matrix

Rejected as a certificate. It is a useful diagnostic but supplies neither
interval arithmetic nor a uniform small-box enclosure.

### 2. Use one entrywise Cauchy hull for every finite-band direction

Rejected after a direct Arb pilot. The hull closed algebraically but returned

```text
b_LM <= 0.03474701465023057,
```

which is too broad compared with the approximately `0.019` admissible scale.
The loss comes from discarding coefficient correlations before applying the
linear one-high response.

### 3. Certify each finite mode and combine afterward

Selected for the diagonal response only. For each even degree `l` from 10
through 240:

1. build the whitened interaction direction
   `V_l = -sqrt(w_l) G_l`;
2. evaluate the fixed-mass diagonal response
   `q_l = D2 F[V_l,V_l]` uniformly on the small P2468 box;
3. retain the four direct correlated cross coefficients as diagnostics;
4. write one exact-key checkpoint record.

The diagonal bound is

```text
d_M <= sum_l upper(q_l)
```

It uses positivity of the fixed-mass response and the trace bound on its
largest eigenvalue.

The direct interval cross route is not selected for the Schur input. A partial
P10-P22 pilot already gave `0.0227035`; P10 alone gave `0.0212411` although
the signed center value is `0.01685635`. The dependency loss is too large for
the low-correction radius.

### 4. Transport the cross block from the center by Taylor expansion

Selected. Split the finite band into nine orthogonal support groups:

```text
P10, P12, P14, P16, P18-P20, P22-P30,
P32-P60, P62-P120, P122-P240.
```

For one-degree groups use the exact signed Arb direction. For a multi-degree
group use an entrywise Cauchy hull only within that orthogonal group. Compute:

```text
b0 = certified center low-high cross norm
C3 = certified one-high/two-low tensor norm on the small box
C4 = 478-leaf P10/P12+ exactly-one-high/three-low norm
R  = 2 * (0.0045 / 16)
```

Then use the outward Taylor bound

```text
b_LM <= b0 + C3 R + C4 R^2 / 2.
```

The center evaluator uses a symmetric radius
`(0.0045 / 16) / 2^20`, because the existing Arb box interface requires
positive width. This tiny box contains the exact center, so its response is a
valid enclosure of `b0`; the Taylor displacement radius remains measured from
the exact center.

The completed 478-leaf C1 artifact supplies `C4`, with authoritative upper
`2098.76995175086`. This is the precise way the existing P10/P12 work enters
the finite-band source route.

## Artifact Contract

The authoritative artifact contains exactly 116 unique degree keys:

```text
10, 12, ..., 240.
```

Every modal row records:

- the frozen source and small-box certificate identifiers;
- degree and interaction weight;
- diagonal response interval upper;
- four direct cross-response interval diagnostics;
- the fixed-mass and one-high closure flags;
- elapsed time and status.

The merge rejects duplicate, missing, failed, foreign, or non-finite records.
The compressed artifact and its uncompressed canonical JSONL stream receive
SHA256 hashes.

The source fingerprint hashes the frozen physical/source contract, not raw
post-solve binary64 generator bytes. This makes clean replay independent of
macOS/Linux last-bit solver drift. Checkpoints produced by the earlier
platform-specific key are accepted only when their key equals the locally
recomputed legacy key; each row is then revalidated and canonicalized to the
frozen contract key before artifact creation. Arbitrary legacy keys remain
foreign and fail closed.

A second artifact contains exactly the nine support groups. Every row records
four center first responses, one reconstructed third-tensor Frobenius upper,
and the exact source fingerprint. Its merge has the same fail-closed
duplicate, missing, failed, and foreign-record rules.

## Three-Block Assessment

After replaying both artifacts, the checker combines

```text
d_high <= d_M + d_H
b_total <= sqrt(b_Taylor^2 + b_LH^2).
```

It recomputes the Schur determinant and the low/high correction radii using
the authoritative L200 low response and residual. This is a necessary
zero-high-correction-base source budget.

It is not yet a continuum-source theorem. The derivative bounds are uniform
over the small P2468 box but not over the resulting nonzero `M` and `H`
correction. A later Taylor/Krawczyk transport must keep the corrected point
inside a neighborhood on which the same block bounds remain valid.

## Failure Semantics

The package fails closed if:

- the L200 small box is not authoritative and closed;
- any expected degree is missing or duplicated;
- any modal diagonal or Taylor group response is non-finite or unenclosed;
- the PSD trace, Taylor, or orthogonal aggregation does not replay outwardly;
- the 478-leaf C1 artifact does not replay on the same authoritative source;
- the combined three-block Schur determinant is nonpositive;
- any nonzero-high-base, continuum-source, coercivity, or full-sphere flag is
  promoted.

## Claim Boundary

Closed only if the authoritative artifact and assessment pass:

```text
uniform small-box finite P10-P240 diagonal response = 1
Taylor-transported P2468/P10-P240 cross response   = 1
zero-high-correction-base three-block budget        = 1
```

Still open:

```text
nonzero P10 perturbation base transport             = 0
nonzero P12-or-higher perturbation base transport    = 0
finite-band/tail derivative transport               = 0
continuum source                                    = 0
continuum coercivity                                = 0
full-sphere orientation                             = 0
```
