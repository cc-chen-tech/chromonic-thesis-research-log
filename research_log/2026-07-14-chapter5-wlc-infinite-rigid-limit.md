# Chapter 5 exact-infinite WLC rigid limit

## Question

Does finite bending flexibility genuinely regularize the annealed aggregate
length distribution, and if so, is that regularization uniform as the
persistence length tends to infinity?

This calculation uses the parameter-free baseline

```text
beta=1, stacking energy J=0, excluded-volume scale d=1,
Maier-Saupe strength U=0.
```

No aggregate-length cutoff is present in the reported roots. A finite
`Lmax=40` root at `l_p=10` supplies only the first continuation seed; every
reported point is re-solved with the exact infinite-length spectral closure.

## Derivation tested

For the nematic transfer operator, let `gamma_max` be its dominant eigenvalue
and define the positive distance to the population pole

```text
delta = lambda_eff - gamma_max > 0.
```

The exact geometric resolvent sums all chain lengths. Thus `delta>0` is the
normalizability condition and the dominant-mode contribution gives
`<n>_N ~ delta^-1` only after excited-mode corrections become negligible.

Near a nematic pole, the self-consistent field has harmonic curvature `k`.
The WLC polar boundary layer then has

```text
alpha ~ sqrt(k l_p),
spectral gap ~ sqrt(k/l_p),
1-S_N ~ alpha^-1,
required Legendre scale ~ alpha^(1/2).
```

Combining this localization with pressure equality and the annealed
population balance gives the leading rigid-limit powers

```text
rho_N       ~ R l_p^(1/5),
<n>_N       ~ M l_p^(1/2),
delta       ~ D l_p^(-1/2),
1-S_N       ~ C_S l_p^(-4/5),
modal scale ~ l_p^(2/5).
```

For a positive observable `X`, the numerical test uses the unfitted effective
power

```text
p_X(a,b) = log(X(b)/X(a)) / log(b/a).
```

## Exact-infinite continuation

The final member of each independently re-solved modal pair is:

| `l_p` | final degree | `rho_I` | `rho_N` | `<n>_N` | `S_N` | `delta` | modal error |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 20 | 1.971577 | 2.365507 | 2.845458 | 0.639098 | 0.370017 | 1.30e-4 |
| 20 | 24 | 1.674956 | 2.246663 | 3.294909 | 0.755339 | 0.293397 | 1.18e-4 |
| 30 | 28 | 1.556254 | 2.276997 | 3.759825 | 0.817088 | 0.246766 | 6.05e-5 |
| 50 | 40 | 1.438841 | 2.385555 | 4.591506 | 0.878674 | 0.194384 | 5.57e-5 |
| 70 | 42 | 1.374883 | 2.489425 | 5.309842 | 0.908991 | 0.165030 | 5.46e-5 |
| 100 | 44 | 1.315604 | 2.622067 | 6.242809 | 0.933508 | 0.138356 | 5.35e-5 |
| 150 | 56 | 1.256625 | 2.796998 | 7.552492 | 0.953773 | 0.113053 | 4.83e-5 |
| 200 | 58 | 1.219250 | 2.935232 | 8.669175 | 0.964367 | 0.097926 | 1.97e-4 |
| 300 | 62 | 1.171820 | 3.145952 | 10.536880 | 0.975252 | 0.080080 | 1.55e-4 |

All modal errors are below `5e-4`. Every phase tail is negative, every
coexistence root closes, and every selected crossing has the physical
isotropic-to-nematic pressure-sign direction. At `l_p=300`, the ordered
branch is too narrow for the default five-percent density step; a smaller
local bracket confirms the same physical crossing rather than accepting an
unclassified near-root.

## Effective powers

| window | `p_rho` | `p_<n>` | `p_delta` | `p_(1-S)` |
|---|---:|---:|---:|---:|
| 30 to 100 | 0.11720 | 0.42115 | -0.48059 | -0.84048 |
| 100 to 300 | 0.16580 | 0.47647 | -0.49772 | -0.89965 |
| prediction | 0.20000 | 0.50000 | -0.50000 | -0.80000 |

The high-window values satisfy the predetermined error bounds. The density,
mean-length, and tail-gap exponent errors all decrease from the lower to the
higher window. The order-defect exponent has a larger subleading correction,
as anticipated, but remains inside its wider bound.

At `l_p=300`, the scaled quantities are

```text
rho_N/l_p^(1/5)        = 1.00537
<n>_N/l_p^(1/2)        = 0.60835
delta l_p^(1/2)        = 1.38703
(1-S_N)l_p^(4/5)       = 2.37263
delta <n>_N            = 0.84380
```

The leading asymptotic amplitudes are respectively
`0.90913, 0.79043, 1.26513, 1.09133`. In particular,
`delta<n>_N` decreases from `0.92780` at `l_p=30` to `0.84380` at
`l_p=300`, rather than approaching one. The powers are therefore validated
over the tested range, while the prefactors remain preasymptotic. No
correction was fitted to hide this discrepancy.

## Physical conclusion

Finite flexibility regularizes the annealed length distribution pointwise:
for every tested finite `l_p`, `delta>0` and `<n>_N` is finite even though all
aggregate lengths are included exactly.

The length regularization is not uniform in the rigid limit. The measured
powers give

```text
l_p -> infinity: delta -> 0, <n>_N -> infinity, S_N -> 1.
```

The boundary-layer derivation additionally predicts that the required angular
degree grows like `l_p^(2/5)`. The present calculation independently closes a
modal pair at every persistence, but it prescribes increasing pairs; it does
not measure the minimum converged degree or demonstrate fixed-degree failure.
That angular nonuniformity therefore remains an analytic prediction rather
than a numerical result of this reproduction. The exact-length calculation
does resolve the earlier `Lmax` ambiguity: the long-chain growth is not a
finite-length truncation artifact, while finite flexibility prevents
divergence at every fixed persistence length.

## Claim boundary

This is a controlled numerical confirmation of the derived rigid-limit
exponents through `l_p=300` in the axisymmetric second-virial WLC theory, with
exact chain-length closure and paired angular-cutoff checks. It does not
establish the minimum required degree as a function of persistence. It is not
a uniform nonlinear error proof, a completed prefactor expansion, a
three-dimensional arbitrary-orientation result, or a material-specific fit.

Reproduce with:

```bash
PYTHONPATH=src:. python scripts/check_chapter5_wlc_infinite_rigid_limit.py
```
