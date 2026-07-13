# Chapter 5 Exact-Infinite WLC Fractionation Design

## Objective

Replace the finite-`Lmax` evidence behind the Chapter 5 length-fractionation
law with an exact aggregate-length spectral result. At each closed I-N root,
derive and evaluate:

```text
rho_n^N/rho_n^I,
<n>_N/<n>_I,
t_N-t_I,
the depleted-to-enriched crossover length.
```

Then test the previously derived high-persistence laws on the modal-converged,
exact-infinite binodal through `l_p=300`.

This stage uses `U=0`, `beta=1`, `J=0`, and `d=1` for the rigid-limit
reproduction. It adds no fitted exponent, prefactor, or interaction.

## Alternatives considered

1. Increase `Lmax` beyond 160 in the existing fractionation script. This
   preserves a simultaneous length/angular truncation and cannot prove that
   the long-chain enrichment is physical.
2. Report only the exact mean-length ratio from the new infinite root. This
   removes `Lmax` but loses the length-resolved depletion/enrichment mechanism.
3. Use the finite-modal spectral decomposition to sum all lengths and recover
   each requested integer class exactly. This is the selected approach because
   it gives both exact moments and the full phase-preference law without a
   second coexistence solver.

## Exact spectral population law

For the nematic WLC generator, write eigenvalues `gamma_i`, isotropic-boundary
projection weights `a_i=|<0|i>|^2`, and

```text
t_i=gamma_i-lambda_eff,N < 0.
```

The annealed aggregate density at integer length `n` is

```text
rho_n^N=q sum_i a_i exp(n t_i),
q=exp(-beta J).                                   (1)
```

The isotropic phase is geometric:

```text
rho_n^I=q r_I^n,
r_I=exp(-lambda_eff,I).                           (2)
```

Therefore the common stacking factor cancels exactly:

```text
L_n = log(rho_n^N/rho_n^I)
    = log[sum_i a_i exp(n t_i)]-n log r_I.         (3)
```

Equation (3) is evaluated with a log-sum-exp operation. To make the sampled
crossover unambiguous, requested diagnostic lengths must be the contiguous
grid `1..N`. No maximum length enters the thermodynamic root or moment
calculation.

## Thermodynamic decomposition

The same identity can be written

```text
L_n = Delta log Qbar_n-n Delta lambda_eff         (4)
    = Delta log Qbar_n
      -n Delta c_0
      -n Delta lambda_phys,
c_0=2 d rho kappa_0.                              (5)
```

The three terms isolate orientational partition advantage, the isotropic
excluded-volume density penalty, and chemical-potential mismatch. At a closed
coexistence root the last term must vanish within tolerance. The direct
spectral ratio and equation (5) must agree for every requested length.

## Exact moments and tail criterion

The root already contains exact length sums. Define

```text
F_mean=<n>_N/<n>_I.                               (6)
```

The absolute and relative tail exponents are

```text
t_I=log r_I < 0,
t_N=max_i t_i < 0,
Delta t=t_N-t_I.                                  (7)
```

Both negative absolute tails are required. `Delta t>0` means sufficiently
long aggregates are enriched in N, while remaining normalizable in both
phases.

If the dominant eigenvalue has total projection weight `A_0`, then

```text
L_n=log A_0+n Delta t+o(1),
n_x,tail=-log A_0/Delta t.                        (8)
```

The implementation sums weights over numerically degenerate dominant modes.
It reports both equation (8)'s continuous tail crossover and the first
requested integer length with `L_n>0`. It does not assume a unique crossing
unless the sampled ratios verify one.

## High-rigidity prediction

The existing boundary-layer theory gives

```text
<n>_I -> m_I*,
<n>_N ~ M l_p^(1/2),
t_N ~ -D l_p^(-1/2),
A_0 ~ 2/[A l_p^(4/5)].                            (9)
```

Consequently

```text
F_mean ~ (M/m_I*) l_p^(1/2),                      (10)
Delta t -> Lambda_I=-log r_I*,                    (11)
n_x ~ [4/(5 Lambda_I)] log l_p+O(1),              (12)
n_x/<n>_N -> 0.                                   (13)
```

No exponent or amplitude is fitted. Evaluate exact-infinite final-modal roots
at

```text
l_p=(10,20,30,50,70,100,150,200,300)
```

using the already validated paired modal schedule. Report effective powers for
`F_mean` on `(30,100)` and `(100,300)`, and compare the exact relative tail and
tail crossover with equations (11)-(12).

## Interfaces

Create `src/chromonic/chapter5_wlc_infinite_fractionation.py` with:

```text
Chapter5WLCInfiniteFractionationLaw
evaluate_chapter5_wlc_infinite_fractionation(root, lengths)
```

The result records exact log ratios, the three-term decomposition, exact mean
ratio, absolute and relative tails, dominant overlap, asymptotic tail
crossover, sampled crossover, and bounded validity flags. It consumes
`Chapter5WLCInfiniteCoexistenceRoot`; it does not solve coexistence again.

Create a reproduction script that obtains exact-infinite roots through
`continue_chapter5_wlc_infinite_rigid_refinement(...)` and evaluates only the
final member of each modal pair.

## Verification gates

1. Reject unconverged roots and any requested length grid other than a
   contiguous positive integer sequence `1..N`.
2. Reconstruct equation (3) from explicit finite-length WLC partition factors
   to floating-point tolerance.
3. Reconstruct equation (5) length by length; require the physical multiplier
   mismatch to remain within coexistence tolerance.
4. Reproduce both exact phase means from the spectral moments already stored
   in the root.
5. Require `t_I<0`, `t_N<0`, and `Delta t>0` at every rigid-limit endpoint.
6. Require every final-modal endpoint to come from a converged physical
   crossing. Add a fractionation-specific paired-modal error over mean ratio,
   relative tail, dominant weight, spectral crossover, and normalized `L_n`;
   require it below `5e-4` at every persistence.
7. Verify that the high-window mean-ratio power lies within `0.06` of `1/2`
   and is closer than the low-window power.
8. Verify that `Delta t` moves toward `Lambda_I`, the sampled crossover is
   nondecreasing, and crossover divided by `<n>_N` decreases. Treat the
   logarithmic form as an analytic prediction unless its slope is separately
   resolved.
9. Keep prefactor discrepancies diagnostic-only; do not fit corrections.
10. Preserve all existing finite and infinite WLC tests.

## Claim boundary

Passing these gates establishes an exact-infinite, finite-angular-modal
fractionation law for the axisymmetric annealed WLC binodal and a controlled
numerical test of equations (10)-(13) through `l_p=300`.

It does not prove a unique crossover for every admissible field, uniform
angular convergence as `l_p` tends to infinity, arbitrary three-dimensional
orientation, or material-specific dependence on salt and solvent.
