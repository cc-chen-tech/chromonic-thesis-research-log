# Chapter 5 L400 quartic-direction production runner

## Purpose

The retained `P2,P4,P6,P8` fixed-mass fourth response is a homogeneous
four-variable quartic.  Its 35 coefficients can be reconstructed exactly from
the existing 35-direction integer design.  The directions are therefore an
exact finite-dimensional interpolation scheme, not a sampled sphere.

The authoritative source is expensive: rebuilding the continuation

```text
L=12,40,80,120,160,200,240,300,400
```

took approximately 27 minutes on the reference workstation.  The old runner
rebuilt that source on every invocation, so interrupting before the first
direction discarded all progress.

## Durable source cache

The runner now separates source construction from direction evaluation.  It
atomically stores a no-pickle NumPy archive containing:

- the `201 x 201` WLC generator;
- the four low Gaunt matrices;
- the four interaction weights;
- the effective multiplier, molecular density, certified spectral-gap input,
  and root residual.

Loading fails closed unless every field, shape, finite-value condition,
positive interaction weight, positive gap, and residual threshold is
satisfied.  A SHA-256 signature also includes the exact binary arrays and
scientific metadata, and the direction checkpoint refuses a source-signature
mismatch.

## First production checkpoint

Under the pinned python-flint runtime and `PYTHONWARNINGS=error`, the source
cache contains:

```text
generator shape             (201,201)
top-four Gaunt shape         (4,201,201)
spectral-gap lower input     0.1593281763298324
source max residual          3.1772238297386813e-12
```

The first direction completed in 727 seconds and reproduced the independent
`P2` certificate:

```text
direction                    (1,0,0,0)
fourth-response interval     [0.52769603394, 2.77705878951]
jet closed                   true
checkpoint                   1/35
```

Both the source archive and per-direction JSON live under the git-ignored
`.chapter5-checkpoints/` directory.  Every completed direction is written
atomically, so subsequent runs resume without recomputing the source or
finished directions.

## Claim boundary

This closes the production workflow and independently reproduces one
direction.  It does not close the four-mode quartic until all 35 direction
intervals have completed and the exact reconstruction has been bounded on the
unit sphere.  Even a closed center quartic would not by itself certify the
full retained `P100` ball or its finite-radius variation; high-mode correlated
response and a fifth-response bound remain separate Gate 5 requirements.

## Runtime-consistent replay and Chapter 5 source binding

The production sweep was restarted as
`.chapter5-checkpoints/chapter5-wlc-quartic-l400-v2.json` under the current
Python 3.9.6 / NumPy 2.0.2 / python-flint 0.6.0 environment.  Results from the
older Python 3.12 / NumPy 2.3.5 checkpoint are not mixed into this run.  The
current checkpoint has closed the first three axes:

```text
P2   [ 0.536150623113,  2.76860420033]
P4   [-0.0845861573471, 0.00203233154025]
P6   [-0.00963333908294, 0.00192162235908]
```

Every direction now also stores the first four fixed-mass multiplier
coefficients.  A read-only replay interface validates the source hash,
direction design, runtime versions, total count, interval orientation, and
multiplier data before reconstructing the four-dimensional multiplier Taylor
jet.  An incomplete checkpoint fails closed; at the three-direction
checkpoint the Chapter 5 low-ball context checker reports
`checkpoint is incomplete: 3/35 directions`.

`chapter5_wlc_arb_low_ball.py` then binds a completed replay to the actual
Chapter 5 L400 source density, generator, Gaunt matrices, interaction weights,
spectral gap, multiplier, and physical energy radius.  The generic Chapter 6
interval engine remains shared implementation, but a certificate computed at
the different Chapter 6 ordered density can no longer be substituted through
this interface.  This is infrastructure for the finite-radius low-ball proof;
it is not yet that proof.

## Mixed-direction gate correction

The first `P2+P4` run returned a finite fourth-response interval

```text
[-2.88748624548, 5.92898297682]
```

and four finite multiplier-coefficient intervals, but the checkpoint marked
the direction open.  The cause was not failure of the mass
interval-Newton solve.  The runner had reused
`Chapter6ArbP2CenterFourthResponse.closed`, which additionally asks whether a
generic polarization of that *single diagonal direction* fits the complete
low-variation budget.  That extra budget is appropriate for the old
one-direction P2 proof, but not for exact 35-direction tensor
reconstruction: applying it separately to every interpolation ray double
counts the variation problem and can reject valid center data.

The production direction gate now requires exactly:

```text
fixed-mass multiplier jet enclosed,
center fourth-response interval enclosed.
```

The unit-sphere tensor budget is evaluated only after all 35 intervals are
reconstructed.  A locked `--retry-open-direction` path can replace an earlier
open result but cannot overwrite a closed one.  The `P2+P4` direction is being
recomputed under this corrected semantic; until that retry completes, the
stored false flag remains fail closed.

The retry subsequently reproduced the same containing response interval and
multiplier intervals and changed only the corrected gate:

```text
P2+P4 interval               [-2.88748624548, 5.92898297682]
fixed-mass center enclosed   true
elapsed                      632.765 s
```

This confirms that the first false flag was bookkeeping from the unrelated
single-direction budget, not an interval-Newton failure or a changed
scientific value.

## Unit-ray evaluator revision

The next integer design ray `(2,1,0,0)` closed but produced the wide interval

```text
[-7.44067829847, 63.7056562304].
```

The width came from asking interval Newton to carry a generator direction of
norm `sqrt(5)`.  Quartic reconstruction needs the value on that integer ray,
but homogeneity allows the expensive fixed-mass jet to be evaluated on the
corresponding unit ray and then scaled outward:

```text
fourth response       times ||v||^4,
multiplier order k    times ||v||^k.
```

The implementation realizes the normalization through the rigorously
enclosed interaction-weight scalar, leaving the binary64 Gaunt combination
unchanged.  Interval rescaling encloses both endpoints and the computed
positive scale.  This changes conditioning, not the polynomial being
reconstructed.

Because evaluator semantics are part of a durable proof artifact, the
normalized-ray sweep uses a new source signature and
`.chapter5-checkpoints/chapter5-wlc-quartic-l400-v3.json`.  Only the four
norm-one axes were migrated from v2; on those directions the old and new
algorithms are identical.  Every mixed direction is recomputed.  The v3
checkpoint therefore begins at `4/35` without mixing differently conditioned
mixed-ray intervals.

The first normalized mixed pair closed at the current runtime:

```text
(1, 1, 0, 0)  [-2.88748631626,  5.92898305506]
(1,-1, 0, 0)  [-0.02442885563,  2.18451192975]
```

The asymmetric `(2,1,0,0)` ray also remains broad after unit-ray evaluation
and rigorous rescaling,

```text
[-7.44067914784, 63.7056570500].
```

This large integer-ray interval is not itself the unit-sphere tensor bound;
the exact inverse combines it with the signed pair and the two axes.  It does
identify interval conditioning as a possible obstruction that must be judged
only after the full reconstruction.

An exact rational rank audit explains why the six asymmetric pair rays cannot
simply be deleted.  The 40 projective directions whose coordinates lie in
`{0,+1,-1}` span only a 29-dimensional subspace of the 35-dimensional
quartic space.  The 29 sign directions already present in the design have
rank 29.  Six unequal-amplitude pair directions are therefore necessary to
separate the `x_i^3 x_j` and `x_i x_j^3` coefficients.  For a normalized pair
with amplitude ratio `r`, the interval amplification relevant to that
separation is

```text
(r^2+1)^2 / (r (r^2-1)).
```

Its optimum occurs at `r=1+sqrt(2)` with value four; the implemented `r=2`
has factor `25/6`, only about four percent larger.  Thus replacing the
asymmetric design by another rational ratio cannot remove a large interval
loss by itself.

## Finite-radius cover geometry and target

The source-specific adaptive-cover adapter distinguishes the physical
four-ball of radius `R` from a rectangular interval cell that contains a
piece of its boundary.  A retained boundary box may have a corner outside
the ball, but every cover box lies in `[-R,R]^4`, whose corner radius is
`2R`.  The adapter permits that rectangular superset and then requires the
spectral-gap and multiplier interval-Newton tests to close on the entire
box.  Requiring every rectangular corner to remain inside `R` would make a
finite axis-aligned cover of the ball boundary impossible.

The historical uniform fourth-response target was evaluated with directed
rounding:

```text
C_max = low-response variation budget / R
      = approximately 46.5.
```

The stored value is rounded downward and is accepted only when multiplying it
back by the binary64 radius is no larger than the declared variation budget.
This scalar is not a completed ball enclosure.  It is also superseded as a
standalone Hessian-variation target: the ordered source has a nonzero cubic
tensor, so the correct Taylor charge is

```text
R ||D3 F(0)|| + (R^2/2) sup ||D4 F||.
```

The exact cubic reconstruction and corrected target are recorded in
`2026-07-26-chapter5-wlc-cubic-variation-correction.md`.

## Completed 35-direction center tensor

The runtime-consistent v3 production sweep is now complete.  Every one of the
35 exact interpolation directions closed its fixed-mass multiplier jet and
fourth-response interval under `PYTHONWARNINGS=error`.  A fresh read-only
replay then verified the checkpoint signature, reconstructed the multiplier
Taylor polynomial, and applied the exact rational quartic inverse:

```text
completed directions                 = 35/35
multiplier Taylor enclosed           = true
quartic unit-sphere absolute upper   = 40.0607652929
quartic tensor Frobenius upper       = 18.0213297997
historical center-tensor scale       = 46.5
center tensor below historical scale = true
```

The Frobenius calculation restores the symmetric tensor multiplicities.  If
`c_alpha` denotes the monomial coefficient of a degree-four multi-index, its
ordered tensor contribution is `c_alpha^2/m_alpha`, with

```text
m_alpha = 4! / product_i alpha_i!.
```

Thus the retained `P2,P4,P6,P8` source-center tensor lies below the historical
scale.  This closes the exact finite-dimensional center tensor; it is stronger
than a sampled-direction maximum and does not rely on the looser quartic
unit-sphere triangle bound.  It does not by itself bound Hessian variation,
because the center cubic term must be included and the fourth tensor must be
uniform over the ball.

The following flags remain independent:

```text
P2468 tensor uniformly over the finite ball = false
P10 uniformly over that finite ball         = false
P12-and-higher one-high sector              = false
P12-and-higher multihigh sectors            = false
continuum stationary source                 = false
continuum angular error                     = false
```

The complete multiplier Taylor replay has also been bound back to the L400
source context.  The source-specific context checker passes, so the next
authoritative calculation is the interval cover of the physical P2468 ball;
the center result alone is not promoted to that ball certificate.
