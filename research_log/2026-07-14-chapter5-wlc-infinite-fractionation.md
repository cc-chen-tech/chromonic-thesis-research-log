# Chapter 5 exact-infinite WLC fractionation

## Result

The Chapter 5 annealed WLC binodal now has a fractionation law that is exact in
aggregate length at a checked finite angular cutoff. No aggregate-length
cutoff enters the coexistence root, phase means, tail exponents, or
length-resolved phase preference.

The high-rigidity boundary-layer prediction is

```text
<n>_N/<n>_I ~ l_p^(1/2),
relative tail t_N-t_I -> Lambda_I > 0,
crossover length grows logarithmically,
crossover/<n>_N -> 0.
```

The exact-infinite roots through `l_p=300` give a high-window mean-ratio power
of `0.50757`, compared with the parameter-free prediction `1/2`.
They numerically validate the square-root mean-ratio exponent and the
crossover-to-mean scale separation. The logarithmic crossover form remains an
analytic prediction that is consistent with, but not independently resolved
by, this finite persistence window.

## Exact spectral law

Let `gamma_i` be the eigenvalues of the finite-modal nematic WLC generator,
`a_i` the squared isotropic-boundary projections, and

```text
t_i=gamma_i-lambda_eff,N < 0.
```

For every positive integer length `n`, the nematic and isotropic aggregate
densities are

```text
rho_n^N=q sum_i a_i exp(n t_i),
rho_n^I=q r_I^n,
q=exp(-beta J).
```

Thus

```text
L_n = log(rho_n^N/rho_n^I)
    = log[sum_i a_i exp(n t_i)]-n log r_I.         (1)
```

The common stacking factor cancels exactly. Binding energy changes the
coexistence states and therefore changes `r_I`, the WLC spectrum, and all
prefactors indirectly; it is not a separate phase-selective `nJ` term.

The thermodynamic decomposition is

```text
L_n = Delta log Qbar_n-n Delta lambda_eff         (2)
    = Delta log Qbar_n
      -n Delta c_0
      -n Delta lambda_phys,
c_0=2 d rho kappa_0.                              (3)
```

The three terms are the orientational partition advantage, isotropic-mode
excluded-volume density penalty, and chemical-potential mismatch. The last
term vanishes at exact coexistence. Equations (1)-(3) reconstruct each other
to at worst `1.5e-13` in the reproduction.

## Tail and crossover law

Define

```text
t_I=log r_I,
t_N=max_i t_i,
Delta t=t_N-t_I.
```

Every computed endpoint has `t_I<0` and `t_N<0`, so both distributions are
normalizable. Every endpoint also has `Delta t>0`, so sufficiently long chains
are enriched in N.

If `A_0` is the total projection weight of the dominant, including any
numerically degenerate modes, then

```text
L_n=log A_0+n Delta t+o(1),
n_x,spectral=-log A_0/Delta t.                    (4)
```

The polar boundary layer predicts

```text
<n>_I -> m_I*,
<n>_N ~ M l_p^(1/2),
t_N ~ -D l_p^(-1/2),
A_0 ~ 2/[A l_p^(4/5)].                            (5)
```

Therefore

```text
<n>_N/<n>_I ~ (M/m_I*)l_p^(1/2),                  (6)
Delta t -> Lambda_I=-log r_I*,                    (7)
n_x ~ [4/(5 Lambda_I)]log l_p+O(1),               (8)
n_x/<n>_N -> 0.                                   (9)
```

## Exact-infinite evidence

The final member of each independently checked modal pair gives:

| `l_p` | degree | `<n>_I` | `<n>_N` | ratio | `t_I` | `t_N` | `Delta t` | first enriched `n` | spectral `n_x` | `n_x/<n>_N` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 20 | 1.99050 | 2.84546 | 1.42952 | -0.69793 | -0.37002 | 0.32792 | 4 | 3.67799 | 1.29258 |
| 20 | 24 | 1.88743 | 3.29491 | 1.74571 | -0.75464 | -0.29340 | 0.46125 | 4 | 3.75391 | 1.13931 |
| 30 | 28 | 1.84397 | 3.75983 | 2.03898 | -0.78156 | -0.24677 | 0.53479 | 4 | 3.84740 | 1.02329 |
| 50 | 40 | 1.79955 | 4.59151 | 2.55147 | -0.81124 | -0.19438 | 0.61686 | 4 | 4.01212 | 0.87381 |
| 70 | 42 | 1.77471 | 5.30984 | 2.99195 | -0.82890 | -0.16503 | 0.66387 | 5 | 4.14320 | 0.78029 |
| 100 | 44 | 1.75124 | 6.24281 | 3.56479 | -0.84635 | -0.13836 | 0.70800 | 5 | 4.29702 | 0.68832 |
| 150 | 56 | 1.72745 | 7.55249 | 4.37206 | -0.86486 | -0.11305 | 0.75181 | 5 | 4.48618 | 0.59400 |
| 200 | 58 | 1.71213 | 8.66917 | 5.06340 | -0.87724 | -0.09793 | 0.77931 | 5 | 4.62762 | 0.53380 |
| 300 | 62 | 1.69240 | 10.53688 | 6.22599 | -0.89374 | -0.08008 | 0.81366 | 5 | 4.83372 | 0.45874 |

All phase-boundary paired modal errors remain below `5e-4`. The independent
fractionation-specific modal errors, including normalized `L_n` over
`n=1..200`, relative tail, dominant weight, and spectral crossover, range from
`2.93e-5` to `1.85e-4`. Every root is the physical isotropic-to-nematic
crossing and every phase tail is negative.

The effective mean-ratio powers are

```text
30 -> 100: 0.46401
100 -> 300: 0.50757
prediction: 0.50000
```

The higher window is closer to the prediction. The relative-tail limit is
`Lambda_I=1.12285`; the error decreases from `0.41485` at `l_p=100` to
`0.30919` at `l_p=300`. This direction is correct, but the tail prefactor is
still preasymptotic.

The integer first-enriched length stays at 4 and then jumps to 5 near
`l_p=70`. Consequently its ratio to `<n>_N` has a small upward step at that
point. This is integer discretization, not reversal of the scale separation:
the continuous spectral crossover ratio decreases at every endpoint from
`1.29258` to `0.45874`, and the integer endpoint ratio decreases from
`1.40575` to `0.47452`.

## Relation to the old finite-cutoff evidence

The previous `Lmax=160` reproduction reported mean ratios

```text
l_p=10:  1.429527
l_p=30:  2.039009
l_p=100: 3.564617.
```

The exact-infinite values are `1.429522`, `2.038985`, and `3.564792`.
Therefore the earlier finite-cutoff trend was real, not produced by the
length cutoff. The new result is stronger because chain-length normalizability
is exact and the reported fractionation observables have their own paired
angular check through `l_p=300`.

## Physical interpretation

Nematic order does not simply multiply every length class by the same factor.
Short chains pay the density-gap excluded-volume penalty without gaining
enough orientational partition advantage and are depleted. Long chains
amortize orientational localization over many segments and become enriched.

As rigidity increases, the characteristic N-chain scale diverges as
`l_p^(1/2)`. The boundary-layer derivation makes the depletion/enrichment
boundary logarithmic; the computed crossover grows slowly and its ratio to
the N mean decreases. Thus the tested data show the predicted scale separation
without independently resolving the logarithmic coefficient.

## Claim boundary

Established here:

- I-N density-ratio and thermodynamic-decomposition laws exact in aggregate
  length at the checked finite angular cutoffs;
- normalizable long-chain enrichment at every tested coexistence endpoint;
- modal-converged confirmation of the square-root mean-ratio exponent;
- approach of the relative tail toward its finite positive limit;
- numerical crossover-to-mean scale separation consistent with the analytic
  logarithmic crossover prediction.

Not established:

- a universal unique crossover for every admissible WLC field;
- uniform angular convergence as `l_p` tends to infinity;
- a completed subleading prefactor expansion;
- arbitrary three-dimensional orientation or material-specific salt effects.

Reproduce with:

```bash
PYTHONPATH=src:. python scripts/check_chapter5_wlc_infinite_fractionation.py
```
