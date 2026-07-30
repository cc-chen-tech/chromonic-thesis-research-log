# Chapter 6 WLC: complete finite all-degree C3/C4 P2468 cover

## Result

The complete 478-leaf P2468 artifact has now been replayed with the shared
all-degree C3/C4 certificate.

Every retained leaf satisfies:

- interval-Newton closure of the P2468 base state;
- positive all-length susceptibility;
- a positive finite-angular spectral gap;
- fixed-mass multiplier closure through fourth order;
- all four marked-low C3 responses;
- the shared signed-quadruple high-direction path;
- exact finite-modal infinite-aggregate-length summation;
- both normalized multihigh target comparisons.

The full run reports

```text
source leaves                         = 478
retained leaves                       = 478
failed leaves                         = 0

maximum normalized C3 upper           = 160.000417982774
normalized C3 target                  = 10910.7345998844
C3 margin factor                      = 68.1919131052460

maximum normalized C4 upper           = 206.730017626985
normalized C4 target                  = 43782.2095960076
C4 margin factor                      = 211.784481511565

minimum spectral gap lower            = 0.176772957039595
elapsed time                          = 2393.26 s

full P2468 ball all-degree C3/C4      = 1
full P16+ multihigh sector            = 0
continuum source                      = 0
continuum coercivity                  = 0
```

## Worst leaf

The same leaf maximizes both normalized constants:

```text
leaf = 4.0.0.0

P2 = [-0.00615998188116048, -0.00461998641087036]
P4 = [-0.0123199637623210,  -0.00615998188116048]
P6 = [-0.0123199637623210,  -0.00615998188116048]
P8 = [-0.0123199637623210,   0]

C3 = 160.000417982774
C4 = 206.730017626985
gap lower = 0.180594120116191.
```

Thus the worst C3 and C4 cell is a coherent negative-low-mode region, not an
isolated numerical failure or a cell with the smallest spectral gap.

The minimum-gap leaf is separately

```text
leaf = 0.1.1.0/0/0/0
gap lower = 0.176772957039595.
```

It does not maximize either multihigh response.

## Proof structure

For the finite L60 angular basis:

1. `-G_l/sqrt(2l+1)` is enclosed for every even `l=16,...,120`.
2. Gaunt selection makes every finite-state insertion above P120 exactly zero.
3. `4 sym(H)` contains every signed triple and quadruple of normalized high
   insertions.
4. One interval fixed-mass path over this hull supplies the common derivatives
   for both C3 and C4.
5. Three-linear polarization plus four marked-low directions gives the C3
   fixed-slot Frobenius constant.
6. Four-linear polarization gives the C4 constant.
7. The normalized Onsager high-tail factor converts each fixed-slot constant
   into the complete orthogonal high-degree sector.

The complete P2468 ball is the union of the 478 certified leaves, so the
maximum retained constants are uniform over that ball.

## Verification

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_all_degree_c34_cover.py \
  --mode full \
  --workers 4 \
  --checkpoint tmp/chapter6_all_degree_c34_cover_v1.jsonl
```

The checkpoint contains 478 unique `bounds_key` records, 478 closed cells, and
zero error records.  Re-running the command loads those records and executes
the final global gate without recomputing closed leaves.

The replay now additionally requires checkpoint schema version 2.  Its run
fingerprint binds the verified depth-5 artifact hashes and exact retained
leaf set, the authoritative source, the normalized high-direction Arb hull,
precision, degrees, and C3/C4 targets.  Every cached record is checked against
the current leaf ID, bounds, depth, and configuration before it can contribute
to the global gate.

## Claim boundary

Established:

- complete finite L60/P120 all-degree C2 over the same physical P2468 ball;
- complete finite L60/P120 all-degree C3 over the physical P2468 ball;
- complete finite L60/P120 all-degree C4 over the physical P2468 ball;
- exact finite-modal infinite-aggregate-length sums;
- provenance-bound, resumable, fail-closed 478-leaf certificates.

Not yet established:

```text
combined finite C2/C3/C4 ledger       = 0
full P16+ multihigh sector            = 0
angular cutoff L -> infinity          = 0
non-axisymmetric full-sphere source   = 0
continuum source enclosed             = 0
continuum coercivity                   = 0
```

The separate C2, C3, and C4 finite-ball gates now close.  A single combined
theorem ledger and the infinite-angular tail remain separate open steps.
