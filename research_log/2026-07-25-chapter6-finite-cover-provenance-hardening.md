# Chapter 6 finite-cover provenance hardening

## Scope

This record concerns the Chapter 6 source state and its finite L60/P120
angular representation.  It is not a Chapter 5 coexistence result and does not
close the continuum angular limit.

## Replayed finite-ball results

The complete 478-leaf P2468 cover was replayed for all three response orders:

```text
C2 maximum normalized upper = 3.70747584505843
C2 normalized target        = 4440.11965684677
C2 margin factor            = 1197.61256510001

C3 maximum normalized upper = 160.000417982774
C3 normalized target        = 10910.7345998844

C4 maximum normalized upper = 206.730017626985
C4 normalized target        = 43782.2095960076

source leaves                = 478
retained leaves              = 478
failed leaves                = 0
```

The projected P122+ return-path tail also remains closed after replacing the
binary64 field norm accumulation by Arb-enclosed square roots, products, and
sums:

```text
P122 tail normalized C4 upper = 3082.84275716128
normalized C4 target           = 43782.2095960076
margin factor                  = 14.2018951483347
```

## Artifact and checkpoint binding

The finite-ball checkers now fail closed unless the selected depth-5 artifact
satisfies all of the following:

1. the compressed SHA-256 equals the recorded authoritative hash;
2. the uncompressed SHA-256 equals the recorded authoritative hash;
3. the retained set contains exactly 478 unique leaf IDs;
4. the retained set contains exactly 478 unique bounds keys;
5. the retained `(leaf_id, bounds_key)` set equals the authoritative set.

Checkpoint schema version 2 adds a run fingerprint binding:

- both artifact hashes and the retained-set hash;
- the authoritative source state;
- the finite normalized high-direction Arb hull;
- precision, angular degrees, targets, length prefix, backend, and refinement
  configuration.

Each replayed record must also match the current task's leaf ID, refinement
depth, coordinate bounds, bounds key, precision, degrees, targets, and schema.
A stale record is ignored and recomputed rather than counted as coverage.

Regression tests reject substituted, missing, and duplicated artifact leaves,
stale run fingerprints, task mismatches, and claim-boundary promotion.

## Claim boundary

Established at the Chapter 6 source:

- finite L60/P120 all-degree C2 over the complete P2468 ball;
- finite L60/P120 all-degree C3 and C4 over the complete P2468 ball;
- the P122+ C4 tail along the projected multiplier path;
- provenance-bound, fail-closed checkpoint replay for those finite covers.

Not established:

```text
full P16+ multihigh sector              = 0
full fixed-mass multiplier matching     = 0
continuum source enclosed               = 0
continuum coercivity                     = 0
Chapter 5 continuum angular limit        = 0
```

The finite-cover results therefore cannot be promoted to a continuum
coercivity theorem or to a Chapter 5 phase-stability theorem.
