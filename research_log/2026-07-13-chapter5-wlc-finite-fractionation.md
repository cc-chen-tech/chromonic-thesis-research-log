# Chapter 5 Finite-Amplitude WLC Fractionation Laws

## Result

Length fractionation in the annealed WLC theory can be separated into two
exact finite-amplitude laws:

1. a fixed-density tangent law along the stable-mode-eliminated free-energy
   profile;
2. a coexistence law for the complete length-by-length I-N density ratio.

Together they explain why stronger nematic order shifts molecular mass from
short to long aggregates and identify when that shift remains physical in the
infinite-length limit.

## Local tangent law

At fixed `P2` amplitude `a`, the stable variables are

```text
x=(w_4,w_6,...,w_M,lambda_eff).
```

They satisfy `R_s(x,a)=0`, where `R_s` contains every stable angular residual
and the molecular-mass residual.  The implicit-function theorem gives

```text
x'=-[partial_x R_s]^{-1}partial_a R_s.             (1)
```

For the exact WLC propagator,

```text
partial log Qbar_l/partial w_k=-l f_lk.
```

Hence

```text
d log rho_l/da=-l[lambda_eff'+h_l],
h_l=sum_k f_lk w_k'.                               (2)
```

Mass conservation closes the multiplier derivative without fitting:

```text
lambda_eff'
 =-[sum_l l^2 rho_l h_l]/[sum_l l^2 rho_l].        (3)
```

With molecular weights `p_l=l rho_l/rho` and length-biased weights
`q_l=l^2 rho_l/M_2`, the mean-length response is

```text
d log<l>/da=<l>[<h>_p-<h>_q].                     (4)
```

Equation (4) is the finite-amplitude counterpart of the previously derived
quadratic weak-order coefficient.  If `h_l` increases with length, `<h>_q` is
larger than `<h>_p`, so `d log<l>/da<0`.  A stronger prolate field has more
negative `a`; therefore mean length increases with order.

The reproduction at `a=-1.3`, `rho=4.3`, and `l_p=10` satisfies the
differentiated field equations and mass identity.  Independently re-solving
the constrained WLC state at `a+/-2e-4` reproduces every population derivative,
the multiplier derivative, and equation (4) to relative error below `2e-5`.

At this finite-amplitude point, the response per monomer is monotone.  Thus
increasing order depletes the short classes and enriches the long classes.
This monotonicity is checked for the state; it is not asserted for all WLC
fields.

## Exact two-phase law

The annealed mass-action distributions give

```text
log(rho_l^N/rho_l^I)
 =Delta log Qbar_l-l Delta lambda_eff.              (5)
```

Using

```text
lambda_eff=lambda_phys+c_0,
c_0=2d rho kappa_0,
```

equation (5) becomes

```text
log(rho_l^N/rho_l^I)
 =Delta log Qbar_l
  -2d kappa_0(rho_N-rho_I)l
  -Delta lambda_phys l.                             (6)
```

The three terms have distinct meanings:

- `Delta log Qbar_l` is the nematic orientational partition advantage;
- the density-gap term penalizes putting a long aggregate into the denser
  phase through the isotropic excluded-volume mode;
- the final term measures failure of chemical equilibrium and vanishes at
  coexistence.

The common stacking energy `J` cancels explicitly from equation (5).  It
changes fractionation indirectly by moving the coexistence densities, fields,
and baseline distribution, but it does not supply a separate length-dependent
preference between phases.

## Spectral long-chain criterion

For long chains, the WLC matrix exponential is governed by its dominant
generator eigenvalue `gamma_alpha`:

```text
log Qbar_l^alpha=gamma_alpha l+O(1).
```

Therefore

```text
lim_{l->infinity} l^{-1}log(rho_l^N/rho_l^I)
 =Delta gamma-Delta lambda_eff
 =t_N-t_I,                                          (7)
```

where

```text
t_alpha=gamma_alpha-lambda_eff,alpha
```

is the absolute tail exponent of phase `alpha`.

Positive `t_N-t_I` means the N tail decays more slowly, so sufficiently long
chains are increasingly enriched in N.  This is physical only when both
`t_I<0` and `t_N<0`; otherwise a finite cutoff is hiding a divergent phase.

## Normalizable reproduction

Reproduction command:

```bash
PYTHONPATH=src:. python -W error \
  scripts/check_chapter5_wlc_finite_fractionation.py
```

For modes through `P12`, lengths `1..20`, and `l_p=10`:

| quantity | value |
|---|---:|
| `rho_I` | 1.97215995074 |
| `rho_N` | 2.36322520077 |
| `<l>_N` | 2.83544999389 |
| `S_N` | 0.637561111303 |
| `t_N` | -0.369938887785 |

The first three classes are depleted in N and classes `4..20` are enriched.
The direct log ratios begin

```text
l=1: -0.386722
l=2: -0.381344
l=3: -0.167294
l=4:  0.124290
```

and then approach a constant positive slope fixed by equation (7).  Both tails
are normalizable, so this is not the short-cutoff artifact found in the
`Lmax=3` benchmark.

## Physical mechanism

The crossover is selected by competition between two length-dependent terms:

```text
orientational WLC advantage
versus
density-gap excluded-volume penalty.
```

Persistence increases and reshapes the first term through the WLC spectrum.
The density discontinuity fixes the linear penalty.  Binding energy controls
how much statistical weight reaches long lengths but cancels from the direct
phase preference.  This gives a concrete mechanism for the thesis observation
that ordering can increase mean aggregate length without treating the length
distribution as a preassigned mixture.

## Claim boundary

Established:

- exact finite-amplitude population and mean-length tangent identities;
- exact coexistence ratio decomposition;
- a dominant-eigenvalue criterion for long-chain enrichment;
- a normalizable finite-cutoff reproduction with short depletion and long
  enrichment.

Not established:

- universal monotonicity of the finite-amplitude response for every field;
- infinite-modal convergence in the high-rigidity boundary layer;
- a closed formula for how the coexistence endpoints vary with `J` and `l_p`.

The next analytic step is to insert the high-rigidity binodal scalings into
equation (7) and derive the asymptotic fractionation ratio.
