# Chapter 6 WLC length sums and P246 ball cover

## Purpose

The remaining Chapter 6 stability calculation has two distinct infinite
directions:

```text
chain length n = 1, 2, ...
angular modes P2, P4, P6, P8, ...
```

This entry removes the first cutoff exactly at fixed angular dimension and
records the independent finite-low-mode ball calculation.  It does not merge
those two statements into a continuum-angular claim.

## Exact all-length finite-modal algebra

Let `M(t)` be the one-segment transfer matrix after the annealed chemical
multiplier has been included.  If the certified chemical gap is positive,
then `rho(M(0)) < 1` and the complete annealed sums are

```text
sum_(n>=1) M^n     = M (I-M)^(-1),
sum_(n>=1) n M^n   = M (I-M)^(-2),
sum_(n>=1) n^2 M^n = M (I+M) (I-M)^(-3).          (1)
```

All matrix products and inverses in (1) are evaluated as noncommutative Arb
Taylor series through fourth order.  Thus this route is an exact resolvent
identity in the retained angular space, not a large-chain extrapolation.

For the authoritative L60 source center, the exact all-length fixed-mass
calculation closes with

```text
lambda_0       = 1.89497822226262 +/- 3.82e-15
lambda_1       = -1.394595018168  +/- 5.87e-13
lambda_2       = 0.148646560045   +/- 8.60e-13
lambda_3       = 0.2064016340     +/- 5.35e-11
lambda_4       = 0.477408437      +/- 2.61e-10
P2 fourth      = 0.685759996      +/- 4.89e-10
susceptibility = 21.13661254360   +/- 4.80e-12
```

The exact infinite-length P246 center tensor also closes:

```text
Frobenius upper = 0.7749472940482104
center charge   = 0.009547322580382633
susceptibility lower = 21.1366125436
length_cutoff_removed = 1
```

This source result is replayed by

```text
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_arb_p246_infinite_center.py --mode full
```

The authoritative replay passed in `40.95` seconds while the complete-ball
job was running concurrently.

Direct interval inversion on a wide parameter box is substantially more
wrapping-sensitive than at the source.  This is an interval dependency issue,
not evidence for a physical divergence.  Therefore the independent ball
calculation below retains the existing `N=200` finite part plus its strict
positive all-length tail enclosure.

## Exact binary finite-part identity

The old finite part formed all powers successively, requiring `O(N)` matrix
Taylor products.  The new binary recurrence tracks

```text
P_N = M^N,
S_N = sum_(n=1)^N M^n,
W_N = sum_(n=1)^N n M^n,
U_N = sum_(n=1)^N n^2 M^n.
```

For `N=2m`, exact noncommutative identities give

```text
P_2m = P_m P_m,
S_2m = S_m + P_m S_m,
W_2m = W_m + P_m (m S_m + W_m),
U_2m = U_m + P_m (m^2 S_m + 2m W_m + U_m).       (2)
```

Odd lengths add the final power.  Equation (2) lowers the finite-part cost to
`O(log N)` without changing the represented sum.  Scalar closed forms and a
noncommuting 2 by 2 overlap test cover the implementation.

For the previous source-adjacent `(32,4,2)` Taylor box, the same authoritative
gate changes from

```text
elapsed                 226.04 s -> 54.31 s
box Frobenius upper     1632.4940979 -> 464.809438586
tensor variation charge 20.1122681284 -> 5.72643543976
```

The narrower enclosure is a consequence of less interval dependency in the
binary expression tree; the binary and direct recurrences enclose the same
finite matrix polynomial.

## Complete P246 ball gate

The authoritative complete-ball replay uses

```text
angular source dimension = L60
retained response modes  = P2, P4, P6
initial counts           = (16,4,2)
maximum adaptive depth   = 2
lambda domain radius     = 0.005
finite length cutoff     = 200
tail                     = strict positive all-length enclosure
Arb precision            = 128 bits
```

```text
initial retained boxes       = 120
retained leaf boxes          = 120
enclosed cells               = 120
failed leaves                = 0
maximum Frobenius upper      = 754.80607229
tensor variation charge      = 9.29918345819
outward allowance            = 28.3361150295
remaining outward allowance  = 19.0369315713
cover ledger closed          = 1
every retained leaf enclosed = 1
P246 ball budget positive    = 1
P246 ball tensor enclosed    = 1
elapsed                      = 4723.15 s
```

The authoritative command was

```text
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_arb_p246_ball.py --mode full
```

No initial leaf required subdivision.  The maximum is larger than the earlier
single source-adjacent box value `464.809438586`, as expected for a complete
sign-resolved cover, but it uses only `32.82%` of the available outward budget.

## Claim boundary

Established:

```text
exact all-chain-length sum at fixed angular dimension
exact fourth-order fixed-mass multiplier propagation at the source
exact O(log N) finite matrix-polynomial recurrence
strict all-length tail enclosure for the finite-part ball route
complete P246 physical-ball cover by 120 closed Arb cells
positive global tensor-variation budget on that cover
P246_ball_tensor_tube_enclosed=1
```

Not established:

```text
source_specific_p246_ball_certified=0
finite_low_tensor_certified=0
P8_to_L60_tensor_tube_enclosed=0
continuum_source_enclosed=0
continuum_coercivity=0
chapter6_complete=0
```

The next mathematical lift after a successful P246 ball gate is therefore
angular, not longitudinal: certify the P8-to-L60 complement and then pass from
the L60 source to the continuous orientation operator.
