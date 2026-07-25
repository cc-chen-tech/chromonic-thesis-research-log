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
