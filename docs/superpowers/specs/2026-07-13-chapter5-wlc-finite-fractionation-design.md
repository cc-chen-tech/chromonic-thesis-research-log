# Chapter 5 WLC Finite-Amplitude Fractionation Design

## Objective

Derive finite-amplitude length-fractionation laws from the annealed WLC
mass-action distribution.  The result must separate local redistribution along
one constrained phase from redistribution between the coexisting isotropic
and nematic phases.

No polynomial extrapolation from the isotropic spinodal is used.

## Approach selection

Three routes were considered:

1. fit `<l>_N/<l>_I` over a parameter scan;
2. compare only the final numerical length histograms;
3. differentiate the exact constrained mass-action equations and factor the
   exact two-phase density ratio.

Route 3 is selected.  Route 1 gives a correlation without identifying the
mechanism.  Route 2 demonstrates enrichment but does not explain density,
binding-energy, or persistence-length dependence.

## Exact tangent law at fixed molecular density

For one constrained state at amplitude `a=w_2`, write

```text
x(a)=(w_4,w_6,...,w_M,lambda_eff),
R_s(x,a)=(R_4,R_6,...,R_M,R_mass)=0.
```

The implicit-function tangent is

```text
x'=-[partial_x R_s]^{-1} partial_a R_s.            (1)
```

Let `w'=(1,w_4',...,w_M')` and let `f_lk` be the exact segment ODF
coefficients.  The WLC Feynman-Hellmann identity is

```text
partial log Qbar_l / partial w_k=-l f_lk.
```

The annealed mass-action distribution therefore obeys

```text
d log rho_l/da=-l[lambda_eff'+h_l],
h_l=sum_{k>=2} f_lk w_k'.                           (2)
```

Define molecular weights

```text
p_l=l rho_l/rho,
q_l=l^2 rho_l/M_2,
M_2=sum_l l^2 rho_l.
```

Differentiating fixed molecular mass gives the exact identities

```text
lambda_eff'=-sum_l q_l h_l,                         (3)

d log<l>/da=<l>[sum_l p_l h_l-sum_l q_l h_l].      (4)
```

Equation (4) is the finite-amplitude continuation of the weak-order
fractionation coefficient.  If `h_l` is strictly increasing with length, the
length-biased `q` average is larger than the `p` average, so
`d log<l>/da<0`.  Since stronger prolate order has more negative `a`, the mean
length increases with order.  At finite amplitude, monotonicity of `h_l` is a
sufficient condition to test, not an unconditional theorem.

Equation (2) conserves molecular mass, so every nonzero response must contain
both depleted and enriched classes.  A unique crossover follows only when
`lambda_eff'+h_l` is monotone.

## Exact coexistence ratio law

For phases `I` and `N` at the same `beta J`, mass action gives

```text
log(rho_l^N/rho_l^I)
 =Delta log Qbar_l-l Delta lambda_eff.              (5)
```

Split the effective multiplier as

```text
lambda_eff=lambda_phys+c_0,
c_0=2d rho kappa_0.
```

Then

```text
log(rho_l^N/rho_l^I)
 =Delta log Qbar_l
  -2d kappa_0(rho_N-rho_I)l
  -Delta lambda_phys l.                             (6)
```

At coexistence the final term vanishes.  Equation (6) separates:

- the orientational partition advantage, controlled by `l_p` and the nematic
  field;
- the density-gap penalty from isotropic excluded volume;
- the residual chemical-equilibrium mismatch.

The common stacking energy cancels explicitly from (5).  It affects
fractionation only indirectly by shifting the coexistence densities, fields,
and baseline length distribution.

## Long-chain spectral law

For long chains,

```text
log Qbar_l^alpha=gamma_alpha l+O(1),
```

where `gamma_alpha` is the dominant WLC generator eigenvalue.  Therefore

```text
lim_{l->infinity} l^{-1}log(rho_l^N/rho_l^I)
 =Delta gamma-Delta lambda_eff
 =t_N-t_I,                                          (7)
```

with each phase tail exponent `t_alpha=gamma_alpha-lambda_eff,alpha`.

Equation (7) is the long-chain enrichment criterion:

- `t_N-t_I>0`: the nematic tail decays more slowly and long chains are
  increasingly enriched in N;
- `t_N-t_I<0`: the isotropic tail decays more slowly;
- physical infinite-support phases additionally require both `t_I<0` and
  `t_N<0`.

This distinguishes true long-chain enrichment from a finite-cutoff artifact.

## Interfaces

Create `src/chromonic/chapter5_wlc_finite_fractionation.py` with:

```text
Chapter5WLCFractionationTangent
Chapter5WLCCoexistenceFractionationLaw
evaluate_chapter5_wlc_fractionation_tangent(...)
evaluate_chapter5_wlc_coexistence_fractionation(...)
```

The tangent result records `x'`, `w'`, `lambda_eff'`, every length-class log
population derivative, both sides of equations (3)-(4), the mass derivative
residual, and monotonicity/crossover diagnostics.

The coexistence result records every term in equation (6), its reconstruction
error, depleted/enriched classes, mean-length ratio, both tail exponents, and
the relative tail exponent from equation (7).

## Verification gates

1. The implicit tangent closes the differentiated stable residual below
   `1e-7`.
2. Equations (2)-(4) agree with independently re-solved centered finite
   differences below relative error `1e-5`.
3. The coexistence ratio decomposition reconstructs direct density ratios
   below `1e-10` absolute error.
4. The `Lmax=20`, `P12`, `l_p=10` reproduction has normalizable I and N tails,
   short-chain depletion, long-chain enrichment, and a single `l=3/4`
   crossover.
5. The measured long-length slope approaches equation (7); no infinite-tail
   claim is made from the short-cutoff `Lmax=3` benchmark.

## Claim boundary

Passing these gates establishes exact finite-modal tangent and coexistence
fractionation identities plus a spectral long-chain criterion.  It does not
prove that `h_l` is monotone for all fields and parameters, nor does it remove
the modal-cutoff convergence blocker.
