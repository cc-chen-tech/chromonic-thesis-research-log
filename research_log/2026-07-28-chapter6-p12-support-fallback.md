# Chapter 6 P12+ one-high support-hull fallback

## Question

Can the axisymmetric fixed-mass P12+ exactly-one-high sector be enclosed on
every one of the 478 certified P2468 leaves without treating a finite chain
cutoff or a smoke run as physical evidence?

The full cover uses even insertion degrees P12 through P120 together with the
matched P122+ angular tail. The finite and tail contributions are combined in
their orthogonal Frobenius norm before comparison with the mixed fourth-tensor
target.

## Observed legacy failure

The original two-group finite hull completed most leaves but produced one
non-finite interval:

```text
leaf_id = 4.3.0.1
error = ValueError:directional_upper_bounds[10] must be a finite real scalar
```

The failed record is retained in the raw v1 checkpoint. It is not accepted as
a completed task and will not appear in the immutable v2 artifact.

This error is an interval-evaluation failure, not a negative physical budget.
The two-group calculation combines the exact cubic directions only by absence
or presence of P8. On this leaf that grouping loses enough dependency
information to make one directional response non-finite.

## Structural fallback

The fallback partitions the same 20 exact cubic directions into six disjoint
support classes of sizes

```text
(3, 6, 1, 1, 6, 3)
```

No physical radius, source leaf, insertion degree, tail boundary, target, or
Arb precision is changed. Only the deterministic interval hull partition is
refined.

An authoritative 128-bit evaluation on the failed leaf returned:

```text
finite P12--P120 Frobenius upper = 480.77934220996025
P122+ tail Frobenius upper       = 981.1054796017715
complete orthogonal upper        = 1092.5734474169071
mixed fourth-tensor target       = 2701.7360817140816
target margin factor             = 2.4728187272916085
projected spectral gap lower     = 0.19272661000395386
failed gate                      = none
```

Thus the legacy failure is removed by a sharper enclosure on the same
mathematical cell. A separate v2 rerun wrote the result directly as an exact
checkpoint record so that the final artifact does not rely on transcribed
terminal output. Its raw SHA256 is
`31084d361e8b851d718ffe99567cab852555080de8890a20b1689358cfcde0ac`.

## Fail-closed artifact rule

The v2 cover binds every record to:

- the authoritative depth-5 P2468 artifact path and integrity checker;
- exact leaf id, refinement depth, coordinate bounds, and binary64 bounds key;
- 128-bit precision;
- either `legacy-2` metadata or the single designated `support-6` fallback;
- literal boolean closure gates;
- a recomputed outward-rounded orthogonal norm and margin.

The builder requires exactly one passing record for every source leaf. It
retains the failed v1 fallback record only as a diagnostic, replaces it only
with the exact support record, and rejects duplicates, missing records,
foreign certificates, extra keys, or altered norms.

## Claim boundary

If the 478-leaf replay closes, it establishes only the P12+ exactly-one-high
sector over the certified axisymmetric P2468 base ball. It does not establish:

- a nonzero P12-or-higher base coordinate;
- P12+ sectors with two, three, or four high insertions beyond the separately
  certified multihigh ledgers;
- a continuum source enclosure;
- continuum free-energy coercivity;
- full-sphere arbitrary orientation;
- global phase selection or a material-level chromonic fit.

The corresponding broad flags remain false.

## Current status

The five local v1 shards closed all 478 authoritative source keys with no
duplicate or extra rows. The legacy two-group run retained exactly one failed
diagnostic, leaf `4.3.0.1`, and the builder replaced only that row with the
committed support-six certificate. An independent remote shard-0 run also
closed its full `96/96` source keys and was retained as separate raw evidence.

The immutable v2 artifact is:

```text
data/processed/chapter6-p12-plus-one-high/
  chapter6_p12_plus_one_high_cover_v2.jsonl.gz
```

Its deterministic hashes are:

```text
raw SHA256  = 624f3bf915b50bd761ed4b5df8f441b09df8385449f20db0654f8f33dbe89b04
gzip SHA256 = 2a770379c0ffd1e34b2bcc5e98cbbc1c96436ce5d7e6e085c0c5964ae7190c33
```

Zero-recomputation full-mode replay reported:

```text
source leaves                           = 478
enclosed leaves                         = 478
failed leaves                           = 0
maximum finite-band upper               =  848.650563337126
maximum insertion-tail upper            = 1587.60436639701
maximum complete upper                  = 1696.7310545579
maximum-complete leaf                   = 0.1.1.0/0/0/0
mixed fourth-tensor target              = 2701.73608171408
minimum target margin factor            =    1.59231840217485
full P2468-ball P12+ one-high closure   = 1
nonzero high base                       = 0
continuum source                        = 0
continuum coercivity                    = 0
full sphere                             = 0
```

This closes only the P12+ exactly-one-high component. The independent P10
support-hull artifact and the leafwise P10+P12 C1 combination subsequently
closed over the same 478 exact source keys; see
`2026-07-28-chapter6-p10-p12-complete-c1.md`. The broader claim boundaries
above remain unchanged.
