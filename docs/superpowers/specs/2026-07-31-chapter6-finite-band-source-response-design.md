# Chapter 6 Finite-Band Source Response Design

## Goal

Audit the missing finite `P10` through `P240` modal responses on the
authoritative L200 small low-coordinate box, and identify the additional
same-source and fixed-mass identities required before those modal data can be
promoted to a finite L200 response theorem.

## Scope

This package is restricted to the axisymmetric annealed-WLC source at fixed
molecular density. It reuses:

- the authoritative L200 source and symmetric P2468 box of coordinate radius
  `0.0045 / 16`;
- the all-length fixed-mass matrix-direction jet;
- the all-length correlated one-high first-response identity;
- the certified P242+ exterior cross response and continuum occupation result
  only as diagnostics, outside the finite L200 closure gate.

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

Selected for the modal evidence only. For each even degree `l` from 10
through 240:

1. build the whitened interaction direction
   `V_l = -sqrt(w_l) G_l`;
2. evaluate the fixed-mass diagonal response
   `q_l = D2 F[V_l,V_l]` uniformly on the small P2468 box;
3. retain the four direct correlated cross coefficients as diagnostics;
4. write one exact-key checkpoint record.

The candidate trace bound is

```text
d_M <= sum_l upper(q_l)
```

Promoting this sum to a diagonal operator bound requires a separately audited
fixed-mass PSD identity and an energy-whitening isometry. Those two identities
are not supplied by the per-mode records and therefore remain open.

The direct interval cross route is not selected for the Schur input. A partial
P10-P22 pilot already gave `0.0227035`; P10 alone gave `0.0212411` although
the signed center value is `0.01685635`. The dependency loss is too large for
the low-correction radius.

### 4. Transport the cross block from the center by Taylor expansion

Considered, but not closed. Split the finite band into nine orthogonal support
groups:

```text
P10, P12, P14, P16, P18-P20, P22-P30,
P32-P60, P62-P120, P122-P240.
```

For one-degree groups use the exact signed Arb direction. For a multi-degree
group use an entrywise Cauchy hull only within that orthogonal group. Compute:

```text
b0 = certified center low-high cross norm
C3 = certified center one-high/two-low tensor norm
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

The completed 478-leaf artifacts supply a numerical diagnostic
`C4 <= 2098.76995175086`, but not an authoritative single-source value. The
P2468 leaf cover uses the L60 source-state fingerprint
`6c481ee7548087770d4ad8507703c98d733c62a99c5da34f1b595e2e3297dc0f`;
the P10/P12 workers use an L120 continuation state that was not recorded in
their artifacts. The L200 source used here has fingerprint
`58ad5621527f9e4976c4579108d1bbc7c918255f0dea42c6363ea8297aefef80`
on the remote computation host. A clean macOS reconstruction instead gives
`27863b3c95d3dd10cee46b90288cdc79013e936ac3ab86661254017d2151b0f9`.
Consequently this C4 value cannot close even a single-source L60/L120 gate,
let alone the L200 Taylor gate. A direct same-state L200 C4 recomputation is
the preferred repair.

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

The source fingerprint binds the exact projected source state, including the
angular cutoff and every binary64 field coefficient. Earlier checkpoints use
a platform-dependent generator-byte key. Such rows may be migrated only when
an immutable provenance manifest authorizes both the legacy key and the exact
checkpoint byte hash, and an independent source-state reconstruction matches
the current L200 fingerprint. A locally recomputed legacy key alone is not
sufficient for cross-platform migration.

A second artifact contains exactly the nine support groups. Every row records
four center first responses, one reconstructed third-tensor Frobenius upper,
and the exact source fingerprint. Its merge has the same fail-closed
duplicate, missing, failed, and foreign-record rules.

## Finite L200 Assessment

The strict theorem candidate uses only

```text
d_high <= d_M
b_total <= b_LM.
```

The P242+ tail and exterior values are printed as diagnostics and do not enter
the determinant, spectral radius, or correction bounds. The finite L200 gate
also requires: the PSD/whitening identity, a low residual bound in the same
energy norm, a same-operator response proof, and a same-source Taylor cross
artifact. All four requirements are currently false.

Even after a finite linear response theorem closes, a nonlinear source theorem
would still require a Taylor/Krawczyk transport that keeps the corrected point
inside a neighborhood carrying the same bounds.

## Failure Semantics

The package fails closed if:

- the L200 small box is not authoritative and closed;
- any expected degree is missing or duplicated;
- any modal diagonal or Taylor group response is non-finite or unenclosed;
- the PSD trace, same-operator, residual-energy, Taylor, or orthogonal
  aggregation does not replay outwardly;
- the 478-leaf C1 artifact does not replay on the same authoritative source;
- the finite L200 Schur determinant is nonpositive;
- any nonzero-high-base, continuum-source, coercivity, or full-sphere flag is
  promoted.

## Claim Boundary

Closed by the completed computation:

```text
exact P10-P240 modal record coverage                = 1
every recorded modal interval enclosure             = 1
```

Still open:

```text
fixed-mass PSD and whitening identity                = 0
same-operator L200 response identity                 = 0
low residual in the interaction-energy norm          = 0
same-source L200 Taylor cross response                = 0
finite L200 linear response theorem                  = 0
finite L200 nonlinear source theorem                 = 0
nonzero P10 perturbation base transport             = 0
nonzero P12-or-higher perturbation base transport    = 0
finite-band/tail derivative transport               = 0
continuum source                                    = 0
continuum coercivity                                = 0
full-sphere orientation                             = 0
```
