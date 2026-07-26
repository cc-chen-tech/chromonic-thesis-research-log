# Chapter 6 sparse ordered-resolvent cover

## Scope

This note concerns the finite `L=60`, axisymmetric, even-Legendre Chapter 6
certificate only.  The low frame is `P2/P4/P6/P8`, the fixed high slots are
`P16/P18`, and the aggregate length sum is exact through the transfer
resolvent.  Nothing below promotes the result to all angular degrees,
non-axisymmetric orientations, continuum source closure, or continuum
coercivity.

## Algebraic reduction

For one ordered pair of high insertions, the old evaluator formed a dense
`3 x 3` upper block lift for the high stages and then a second `3 x 3`
upper block-Toeplitz lift for the common derivative jet.  At the Chapter 6
truncation this produced a `279 x 279` Arb matrix exponential.

The same lift is the finite algebra

```text
E_(i,j,k),  0 <= i <= j <= 2,  0 <= k <= 2,
```

where `(i,j)` records the ordered high-insertion stage and `k` records the
common-path Taylor order.  Multiplication is

```text
(A B)_(i,j,k)
  = sum_(i <= m <= j) sum_(a+b=k) A_(i,m,a) B_(m,j,b).
```

Thus the exponential can be evaluated with 18 small Arb matrices, without
materializing the dense lifted matrix.

For a scaled generator `X/2^s` with certified row-sum norm `r <= 1/4`, the
Taylor polynomial is enclosed by

```text
||R_N|| <= exp(r) r^(N+1) / (N+1)!.
```

The entrywise remainder balls are then propagated through `s` exact
squarings in the same finite algebra.  The all-length sum uses

```text
R_0 = (I - T_0)^(-1),
R_k = R_0 sum_(j=1)^k T_j R_(k-j),
```

with the high-stage triangular inverse evaluated blockwise.  This is an
algebraic re-expression of the former dense lift, not a new approximation.
The sparse helper certifies this algebraic resolvent evaluation only; the
outer Schur evaluator separately certifies convergence of the infinite
length sum from its positive spectral-gap lower bound.

## Validation

The sparse and dense paths overlap on commuting scalar and noncommuting
matrix point inputs.  A separate interval test checks that sparse interval
outputs contain dense point evaluations sampled inside the input balls.

On the authoritative source Schur-jet calculation, the sparse backend gives

```text
fixed-mass Hessian Frobenius upper = 7.513068673563659e-5
elapsed                            = 161.76 s
```

compared with the previous dense source value
`7.51306868157898e-5`.  The intervals overlap.

On a difficult pre-split cover cell whose dense normalized bound was
`4433.619748252189` against target `4440.119656846766`, one ordered path
showed:

```text
dense elapsed                  = 1.64 s
sparse elapsed                 = 0.60 s
dense second-order radius      = 8.157e-2
sparse second-order radius     = 3.833e-4
sparse interval inside dense   = yes
```

The complete cell evaluation changed from about `421.5 s` to `37.0 s` and
returned normalized upper `0.06514010143359353`.

The unsplit depth-5 parent cell also closed directly:

```text
normalized C2 upper = 0.1980262013488401
target              = 4440.119656846766
elapsed             = 93.82 s
```

This supports returning the cover to the 478 certified depth-5 leaves,
without the previous `P2/P4` pre-split.  A complete replay is still required
before asserting uniform `P16/P18` C2 closure over the full finite ball.

## Certificate policy

The cover certificate is versioned as

```text
chapter6-p16-p18-c2-cover-quadratic-v3-prefix200-depth5
```

and records backend

```text
sparse-ordered-taylor-resolvent-v1
```

so dense and sparse checkpoint rows cannot be silently mixed.

## Remaining gate

Run all 478 original depth-5 leaves with the sparse backend and replay the
checkpoint.  Only a complete replay with no missing or failed leaves closes
the finite `P16/P18` C2 cover.  The continuum angular tail and Chapter 6
continuum theorem remain separate problems.
