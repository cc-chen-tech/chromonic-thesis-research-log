# Chapter 6 L60-L200 low-tensor transport boundary

## Question

The finite `P2468` slice theorem uses an `L60` fixed-mass low tensor together
with a separately computed `L200` high response and source residual.  The
missing bridge is whether the low tensor remains uniformly below the Schur
ceiling when the same source potential is represented in the larger angular
space.

This package tests that bridge without introducing `P14`, `P16`, or another
high-mode cover.

## Source identity

The authoritative `L60` and `L200` roots satisfy exact binary64 identity:

```text
density difference                    = 0
lambda difference                     = 0
P2-P60 field max difference           = 0
P62-P200 field L2 norm                = 0
```

Thus the calculation compares two Galerkin representations of one `P60`
source.  It is not transport to a self-consistent source with nonzero omitted
field coefficients.

The immutable depth-5 artifact audit also remains closed:

```text
checkpoint records                    = 547
unique bounds keys                    = 547
retained leaves                       = 478
failed leaves                         = 0
compressed SHA256                     = verified
uncompressed SHA256                   = verified
log SHA256                            = verified
```

The enriched all-degree `C3/C4` artifact was replayed from its compressed
478-record file with no new cell calculation.

## Three-block majorant

The even angular space was split into

```text
E0 = P0-P60
E1 = P62-P120
E2 = P122 and above.
```

For a unit interaction-energy direction in `P2/P4/P6/P8`, the certified
direction block envelope is

```text
[[1.9265012623, 0.74407753,   0          ],
 [0.74407753,   1.9265012623, 0.74400926 ],
 [0,            0.74400926,   1.9265012623]].
```

The diagonal value uses the global multiplication-operator bound
`||V_x|| <= ||V_x||_infinity`; the off-diagonal values use Arb-enclosed
Cauchy-Frobenius bounds.  Harmonic selection gives the exact `E0-E2` zero.

The generic marked-departure aggregate closes algebraically, but its
normalized projected second-order upper is

```text
generic marked C2 upper                = 33.9709071146357
permitted complete low response        = 0.865220291724211.
```

This does not prove that the physical response is large.  It proves that the
absolute-value marked majorant erases too much Schur structure to close this
gate.  Higher marked orders cannot repair an already failed second-order
budget, so no `C3/C4` promotion is attempted.

## Direct L200 enclosure on a preselected local box

The existing `P2468` interval-Newton box evaluator was extended to expose the
normalized fixed-mass second derivative already computed by its quadratic
correlated paths.  The transformation includes both the solved multiplier
coefficient and the affine-predictor second coefficient.  On a preselected
source-localized test box at working radius `R=0.0045`, one `L200` box gives

```text
spectral gap lower                     = 0.209321681442473
uniform quadratic Frobenius upper      = 0.700919034715969
maximum permitted low response         = 0.865220291724211
conditional scalar Schur correction    = 0.00408816184310913
working energy radius                  = 0.0045
conditional scalar radius margin       = 0.000411838156890870.
```

The response bound is rigorous uniformly on this preselected box: the interval
Newton image, susceptibility positivity, ten exact quadratic-frame paths,
finite length prefix, and aggregate length tail all close.  The scalar Schur
substitution is only conditional because no result proves that the actual
four-component correction lies inside this box.

## Full-ball failure

The source-localized box does not contain the entire Euclidean ball.  A single
symmetric box

```text
[-0.0045,0.0045]^4
```

does contain that ball.  With the multiplier domain enlarged to `0.04`, its
first failed gate is

```text
symmetric_ball_first_failed_gate       = susceptibility_positive
```

because the interval susceptibility contains zero.  The earlier smaller
multiplier domain failed sooner at Newton self-mapping; enlarging the domain
therefore identifies the deeper wrapping obstruction.

No orthant subdivision or new grid was started.  The missing lemma is now
specific: either prove componentwise correction localization into the
preselected test box, or construct a non-grid ball-norm susceptibility
enclosure that avoids Cartesian interval wrapping.

## Claim boundary

Closed:

```text
same P60 source at L60 and L200         = 1
depth-5 artifact integrity              = 1
478-record enriched artifact replay     = 1
low-direction block envelope            = 1
preselected-box L200 response           = 1
conditional scalar Schur budget         = 1
```

Open:

```text
componentwise correction localization  = 0
localized L200 transport                = 0
generic marked low-tensor budget        = 0
symmetric radius-0.0045 ball            = 0
finite angular transport L60 -> L200    = 0
uniform L200 low block                  = 0
nonzero high-base transport             = 0
nonzero P10 base                        = 0
nonzero P12+ base                       = 0
continuum source                        = 0
continuum coercivity                    = 0
full-sphere orientation                 = 0
```

The correct result is therefore:

> The same `P60` source has a certified `L200` response bound on one
> preselected local box, and that number fits a conditional scalar Schur
> budget.  Componentwise correction localization is unproved, so neither local
> transport nor a uniform correction-ball theorem is closed; the symmetric
> box first fails at susceptibility positivity.

## Immutable replay and writable checkpoint separation

The enriched 478-record cover is a tracked, immutable replay certificate, not
a resumable checkpoint.  Its compressed SHA-256 is

```text
ce14bccca77ea41f09015a38e38c7e85ee673f6545b1625a70c3e90f8a7c8b98
```

and its frozen certificate id is
`chapter6-all-degree-c34-cover-v3-prefix200-shared4-enriched`.  The transport
checker now reads that gzip only through a hash-bound replay path, then matches
every record against the current depth-5 leaf id, bounds key, angular-degree
set, and C3/C4 target.  It never appends to the tracked file.  Any newly
computed cover outcomes instead use the ordinary untracked checkpoint path;
both plain JSONL and gzip JSONL checkpoints preserve their declared encoding.

The older replay rows predate the current per-record `run_fingerprint`,
`checkpoint_schema_version`, and `precision_bits` fields.  They are therefore
not accepted as current writable checkpoints.  Their admissibility here is
limited to this exact immutable compressed payload plus the explicit
record-by-record configuration comparison above.  A hash mismatch, duplicate
bounds key, missing leaf, target mismatch, or incomplete enriched field fails
closed.  This correction changes reproducibility plumbing only and does not
promote the componentwise, finite-angular, continuum, coercivity, or
full-sphere claims.

## Reproduction

```bash
PYTHONPATH=src:. .venv/bin/python -m \
  scripts.check_chapter6_wlc_l60_l200_low_tensor_transport --mode full
```

The authoritative run completed in `230.96 s` and returned:

```text
source_identity_closed=1
localized_quadratic_frobenius_upper=0.700919034715969
generic_marked_c2_upper=33.9709071146357
preselected_box_response_certified=1
conditional_scalar_schur_budget_verified=1
componentwise_correction_localized=0
localized_transport_certified=0
symmetric_ball_enclosed=0
symmetric_ball_first_failed_gate=susceptibility_positive
finite_angular_transport_certified=0
uniform_l200_low_block=0
nonzero_p10_base=0
nonzero_p12_plus_base=0
check=passed: conditional L200 local budget boundary recorded
```

The checker exits zero because the preselected-box response, conditional
scalar budget, and open transport boundary are all reproduced consistently.
It does not treat an expected open claim as a theorem.  Smoke mode sets every
certificate flag to zero and validates structure only.
