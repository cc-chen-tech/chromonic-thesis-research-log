# Chapter 6 zero-high-base P2468 slice response

## Question

The completed P2468, P10, and P12+ certificates bound high angular responses,
but the Chapter 6 source argument still lacked a uniform low response on a
neighborhood of the ordered source. Can the existing certificates close a
smaller, mathematically explicit source condition without claiming transport
to a nonzero high-mode base?

An exact finite-angular Taylor certificate can be established on the
zero-high-base P2468 slice. Its combination with the L200 residual and
high-response estimates is only a conditional scalar budget: no
L60-to-L200 operator transport theorem is supplied here.

## Restricted Taylor theorem

Let `A(x)` be the fixed-density response Hessian restricted to the four
whitened P2/P4/P6/P8 coordinates, with every P10+ base coordinate fixed to
zero. For `||x|| <= R`,

```text
||A(x)||
  <= ||A(0)|| + ||D A(0)|| R + sup ||D^2 A|| R^2 / 2
  =  a0       + C3 R          + C4 R^2 / 2.
```

The three finite-angular inputs are independently checked:

```text
finite-angular cutoff                    = L60
exact all-length Arb quadratic upper a0  = 0.317428815924247
exact all-length Arb cubic upper C3      = 0.397346683393761
478-leaf P2468 fourth upper C4           = 3129.08846556161
small working energy radius R            = 0.0045
certified P2468 artifact radius           = 0.012319963762321
```

The quadratic and cubic tensors use exact anchored P2468 frames with 10 and 20
directions, respectively. Every direction closes the fixed-mass interval
Newton problem and removes the chain-length cutoff through the certified
geometric tail. In particular, `a0` is reconstructed from exact Arb second
directional derivatives rather than from the older finite-difference
susceptibility diagnostic. The fourth upper is read from the immutable
depth-5 artifact only after its compressed, uncompressed, and log SHA256
checks pass; no 478-leaf recomputation is used here.

The two Taylor charges are

```text
C3 R                                      = 0.00178806007527102
C4 R^2 / 2                               = 0.0316820207138113
uniform restricted low response a(R)     = 0.350898896713331.
```

All scalar Taylor and Schur operations are recomputed at 100 decimal digits.
Upper quantities are converted back to binary64 with an outward step toward
`+infinity`, while determinant, admissible ceiling, and radius margin are
stepped toward `-infinity`.

## Conditional Schur correction

Separately, the L200 Sobolev source residual and occupation estimate are
recomputed at field error `2 E R`, where `E` is the interaction embedding:

```text
high response upper d                    = 0.00437167343111419
source high residual y                   = 0.00396112993373436.
```

If the L60 restricted response is transported to the low block of the same
operator that supplies `d` and `y`, positivity gives
`b <= sqrt(a d)`. The existing two-block Schur algebra then gives

```text
maximum low response allowed by R        = 0.865220291724211
finite-angular restricted response       = 0.350898896713331
conditional Schur energy correction      = 0.00399524217672100
working energy radius                    = 0.0045
remaining radius margin                  = 0.000504757823278998.
```

Thus the L60 P2468 Taylor upper remains below the scalar budget obtained from
the separate L200 residual and high-response numbers. This is not a
finite-angular source bridge: the calculation does not identify the L60
response tensor with the L200 or continuum low block.

## What this closes

Established:

- exact all-chain-length, finite-angular L60 source-center P2468 quadratic and
  cubic tensors;
- immutable 478-leaf P2468 fourth-tensor artifact integrity;
- a uniform L60 P2468-restricted Taylor upper on `||x|| <= 0.0045` at zero
  P10+ base;
- an explicit conditional Schur budget smaller than the same working radius.

This establishes the finite-angular restricted-slice Taylor certificate. It
does not close the Chapter 6 source correction. The next requirement is to
transport that low response from the L60 state truncation to the L200 or
continuous operator.

## Claim boundary

Two independent bridges remain open. First, the L60 low tensor has not been
transported to the L200 or continuum angular state space. Second, the Schur
correction has a nonzero high component, so the corrected point is not known
to remain in the certified zero-high-base slice. The following claims remain
false:

```text
finite-angular transport L60 -> L200     = 0
slice invariance                         = 0
uniform L200 low block off the slice     = 0
nonzero high-base transport              = 0
nonzero P10 base                         = 0
nonzero P12+ base                        = 0
continuum source enclosed                = 0
continuum coercivity                     = 0
full-sphere arbitrary orientation        = 0
```

The next mathematical gate is a quantitative L60-to-L200 low-tensor transport
bound. Only after that closes does it make sense to transport the response
along the specific nonzero high correction, or to build an equivalent
Newton/Krawczyk tube. Increasing insertion degrees without either transport
bound would not strengthen the source theorem.

## Reproduction

```bash
PYTHONWARNINGS=error PYTHONPATH=src:. .venv/bin/python \
  scripts/check_chapter6_wlc_p2468_slice_response.py --mode full
```

The latest authoritative run completed in `63.55 s` and returned:

```text
finite_angular_taylor_certified=1
conditional_schur_budget_verified=1
outward_scalar_arithmetic_certified=1
status=conditional_budget_only
check=passed: finite-angular Taylor certificate and conditional scalar budget verified
```

The final pre-commit Chapter 6 regression returned:

```text
1240 passed, 1 skipped, 28 subtests passed in 1209.98s
```

## Paper and ledger audit

The Chapter 5 minimal-paper claim contract passes with the new S3 supporting
claim (`16 passed`). Its deterministic data build does not currently pass:
the checked-in `fractionation.csv`, `rigid-scaling.csv`, and their two SVGs
differ from the current Chapter 5 checker outputs. Two independent runs in the
same environment produced identical checker SHA256 values, so this is
pre-existing checked-artifact drift rather than stochastic output from this
branch. This bounded Chapter 6 change records the failure but does not replace
those four unrelated Chapter 5 artifacts.
