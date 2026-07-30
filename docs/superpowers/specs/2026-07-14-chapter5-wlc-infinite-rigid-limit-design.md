# Chapter 5 Exact-Infinite WLC Rigid-Limit Design

## Objective

Test the previously derived high-persistence WLC binodal asymptotics against
the exact aggregate-length resolvent closure. Determine whether finite
flexibility regularizes the annealed rigid-chain limit and whether that
regularization is uniform in angular modal resolution.

This stage uses the parameter-free baseline `U=0`, `beta=1`, `J=0`, `d=1`.
It introduces no new interaction and no fitted exponent or prefactor.

## Analytic prediction

The polar boundary-layer theory predicts

```text
rho_N ~ R l_p^(1/5),
<n>_N ~ M l_p^(1/2),
delta=lambda_eff-gamma_max ~ D l_p^(-1/2),
1-S_N ~ C_S l_p^(-4/5),
angular modal scale ~ l_p^(2/5).                   (1)
```

The exact resolvent removes the simultaneous length-cutoff divergence. At
each finite `l_p`, all lengths are included analytically and normalizability
is exactly `delta>0`. The only numerical limit left is the angular degree.

## Continuation architecture

Continue the low-density I-to-N crossing through

```text
l_p=(10,20,30,50,70,100,150,200,300).
```

Use nondecreasing paired modal degrees:

```text
10:(18,20), 20:(22,24), 30:(26,28),
50:(36,40), 70:(40,42), 100:(42,44),
150:(52,56), 200:(56,58), 300:(60,62).             (2)
```

For each degree, prolong the previous Legendre field by preserving existing
coefficients and zero-padding only newly introduced modes. Re-solve the full
infinite phase and coexistence equations; never reuse an endpoint without
re-minimization.

The final two degrees at each persistence form an independent modal pair.
Define the modal error as the largest relative change among

```text
rho_I, rho_N, <n>_N, delta, 1-S_N.                 (3)
```

The bounded gate is `modal_error<5e-4` at every persistence.
For each observable, relative change means
`|X_right-X_left|/max(|X_left|,|X_right|,1e-12)`.

## Effective powers

For a positive observable `X`, define

```text
p_X(a,b)=log[X(b)/X(a)]/log(b/a).                  (4)
```

Use the final modal endpoint at each persistence and report powers for
windows `(30,100)` and `(100,300)`. The high window must satisfy

```text
|p_rho-1/5| < 0.06,
|p_mean-1/2| < 0.06,
|p_delta+1/2| < 0.03,
|p_defect+4/5| < 0.15.                            (5)
```

The first three high-window exponents must be closer to their predictions
than the `(30,100)` exponents. The order-defect exponent is reported without
requiring monotone approach because its subleading corrections are known to
be larger in the available range.

## Prefactors and overlap correction

Report

```text
rho_N/l_p^(1/5),
<n>_N/l_p^(1/2),
delta l_p^(1/2),
(1-S_N)l_p^(4/5).                                 (6)
```

Compare these with the analytic constants, but do not use prefactor agreement
as a reproduction pass condition. The diagnostic `prefactors_converged` label
requires all four relative amplitude errors to improve across the window and
to end below ten percent. In particular, the finite-persistence identity

```text
delta <n>_N -> 1                                  (7)
```

is delayed by excited WLC eigenmodes. Report whether equation (7) approaches
its limit, but do not use it alone to classify all prefactors. If it moves
away from one while the powers converge, classify the exponents as validated
and the prefactors as preasymptotic.

## Physical conclusion to test

Finite flexibility regularizes the length distribution pointwise:

```text
for every finite l_p: delta>0 and <n>_N<infinity.
```

The length regularization is not uniform in the rigid limit:

```text
l_p -> infinity: delta -> 0, <n>_N -> infinity.       (8)
```

Equation (1) separately predicts that the required angular degree diverges.
The reproduction prescribes and checks increasing modal pairs, but does not
measure the minimum converged degree or test fixed-degree failure. Angular
nonuniformity is therefore an analytic prediction, not a numerical gate.

## Interfaces

Create `src/chromonic/chapter5_wlc_infinite_rigid.py` with:

```text
continue_chapter5_wlc_infinite_rigid_refinement(...)
evaluate_chapter5_wlc_infinite_rigid_effective_powers(...)
```

The continuation result records every intermediate root, each modal-pair
error, asymptotic scaled combinations, and a bounded status. It consumes the
existing exact-infinite coexistence solver and rigid asymptotic formulas.

## Verification gates

1. Every exact-infinite phase and coexistence root closes.
2. Both phase tails remain negative at every finite `l_p`.
3. Every modal pair satisfies equation (3)'s threshold.
4. High-window powers satisfy equation (5).
5. Density, mean-length, and tail-gap powers move closer to prediction from
   the lower to higher window.
6. All four amplitude errors determine the separate prefactor-convergence
   status; `delta<n>_N` remains an additional diagnostic.
7. No length cutoff appears in the continuation API or reproduction script.
8. Existing exact-infinite and finite WLC tests remain unchanged.

## Claim boundary

Passing these gates establishes a controlled finite-modal numerical
confirmation of the rigid-limit exponents through `l_p=300`, with exact chain
length closure. It establishes pointwise finite-flexibility regularization and
nonuniformity of the length distribution in the tested axisymmetric
second-virial theory. Angular nonuniformity remains analytically predicted.

It does not prove a uniform nonlinear error bound, the complete asymptotic
prefactor expansion, arbitrary three-dimensional orientation, finite packing,
or Chapter 6 material-specific interactions.
