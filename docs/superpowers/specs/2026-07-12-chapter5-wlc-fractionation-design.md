# Chapter 5 Annealed WLC Fractionation-Law Design

## Objective

Derive the first nonzero, orientation-driven change of the annealed chain-length
distribution near the isotropic WLC state.  The result must prove, rather than
fit, all three statements:

1. longer chains have a larger weak-field nematic order response;
2. at fixed molecular mass, weak nematic order depletes short chains and
   enriches long chains with a unique crossover;
3. the aggregate mean length increases quadratically with the total order
   parameter, with a coefficient whose rigid and flexible limits are explicit.

This stage isolates the local orientation-induced contribution.  It does not
claim to reproduce the full finite-amplitude coexistence fractionation ratio.

## Alternatives considered

### A. Expand mass action using the exact WLC partition derivative

Use the susceptibility already established by the bifurcation theory,
eliminate the order-induced multiplier shift with the molecular-mass
constraint, and derive population and mean-length changes analytically.  This
gives sign theorems and geometric closed forms.

This is the selected route.

### B. Regress the existing binodal table

Fit `<l>_N/<l>_I` against density and persistence length.  This mixes density
partitioning, finite-amplitude order, and local orientational selection, and
cannot prove the sign.  It is rejected as a derivation route.

### C. Derive the full two-phase common tangent at the same time

Expand both coexistence densities, pressure, multiplier, field, and stable
angular modes.  This is ultimately needed for a binodal fractionation law but
would obscure the simpler exact population-tilt theorem.  It follows after the
local law is established.

## Weak-field partition function

For the leading orthonormal field coefficient `w=w_2`, the zero-field WLC
partition function obeys

```text
log Qbar_l(w) = I_l(a) w^2+O(w^3),
a = 3/l_p,
I_l(a) = l/a-[1-exp(-a l)]/a^2
       = l chi_l(a)/2.
```

There is no linear term because `int phi_2 dmu=0`.  The length-specific and
total segment order parameters are

```text
S_l = -chi_l w/sqrt(5)+O(w^2),
S   = -chi_bar w/sqrt(5)+O(w^2),
chi_bar = [sum_l l rho_l chi_l]/rho.
```

Therefore

```text
S_l/S = chi_l/chi_bar+O(S).                         (1)
```

Since

```text
d chi_l/dl = (2/a) d/dl[1-(1-exp(-a l))/(a l)] > 0
```

for every finite `l_p`, longer chains are more ordered at linear order.  The
proof uses `exp(x)>1+x` for `x>0`.  The response saturates at `2l_p/3`, so the
length advantage is bounded for a WLC and unbounded only in the rigid limit.

## Fixed-mass multiplier elimination

Write the order-induced effective multiplier shift as

```text
lambda_eff(w) = lambda_0+c_lambda w^2+O(w^3).
```

Mass action gives

```text
log[rho_l(w)/rho_l(0)]
  = w^2[I_l-c_lambda l]+O(w^3).                    (2)
```

Imposing fixed molecular density,

```text
sum_l l rho_l(w) = rho,
```

determines

```text
c_lambda = [sum_l l rho_l I_l]/[sum_l l^2 rho_l]
          = [sum_l l^2 rho_l chi_l/2]/[sum_l l^2 rho_l].  (3)
```

Thus `c_lambda` is a weighted average of `chi_l/2`.  Because `chi_l` is
strictly increasing, equation (2) has a unique discrete crossover interval:

```text
chi_l/2 < c_lambda: short-chain depletion,
chi_l/2 > c_lambda: long-chain enrichment.        (4)
```

The physical monomer multiplier contains the same constant-field gauge as the
full WLC model.  Equation (4) concerns redistribution at fixed density and is
gauge independent because only the mass-eliminated nonconstant response enters.

## Mean-length law

At fixed molecular density, the mean aggregate length is

```text
m(w) = rho/rho_agg(w).
```

Define

```text
C_w = c_lambda S_1/S_0-[sum_l rho_l I_l]/S_0,
S_n = sum_l l^n rho_l.
```

Then

```text
m(w)/m_0 = 1+C_w w^2+O(w^3).                      (5)
```

`C_w>0` follows from monotone reweighting: the mean of `l` under weights
`l rho_l chi_l` is larger than under weights `l rho_l`.  In terms of the
observable total order parameter,

```text
m(S)/m_0 = 1+A_frac S^2+O(S^3),
A_frac = 5 C_w/chi_bar^2 > 0.                     (6)
```

Equation (6) is the local orientation-driven fractionation law.

## Infinite geometric closed form

For `rho_l=q r^l`, let

```text
G_0(x)=x/(1-x),
G_1(x)=x/(1-x)^2,
G_2(x)=x(1+x)/(1-x)^3,
s=exp(-a).
```

The exact sums are

```text
B = sum_l rho_l I_l
  = q[G_1(r)/a-(G_0(r)-G_0(rs))/a^2],

A = sum_l l rho_l I_l
  = q[G_2(r)/a-(G_1(r)-G_1(rs))/a^2],

c_lambda = A/[q G_2(r)].
```

The positive mean-length coefficient simplifies to

```text
C_w(r,a) = 1/a^2 * {
    1-s(1-r)/(1-rs)
    -[1/(1+r)] [1-s(1-r)^2/(1-rs)^2]
}.                                                   (7)
```

Together with the previously derived `chi_bar(r,a)`, equation (7) closes
`A_frac` without a length sum.

## Limits

For rigid chains, `a -> 0` and `m=1/(1-r)`:

```text
C_w^rigid = m^2(m-1)/(2m-1),
A_frac^rigid = 5m^2(m-1)/(2m-1)^3.                 (8)
```

For a long geometric distribution at fixed finite persistence, `r -> 1`:

```text
C_w -> 1/(2a^2),
chi_bar -> 2/a,
A_frac -> 5/8.                                     (9)
```

The strong-assembly rigid limit of (8) also tends to `5/8`.  The same
dimensionless coefficient is reached by different mechanisms: rigid chains
retain length-proportional response, whereas flexible chains saturate both
the response and the mean-length coefficient.

## Implementation

Create:

```text
src/chromonic/chapter5_wlc_fractionation.py
tests/test_chapter5_wlc_fractionation.py
scripts/check_chapter5_wlc_fractionation.py
research_log/2026-07-12-chapter5-wlc-fractionation.md
```

Public interfaces:

```text
wlc_quadratic_log_partition_coefficient(...)
evaluate_chapter5_wlc_finite_fractionation(...)
evaluate_chapter5_wlc_infinite_fractionation(...)
chapter5_wlc_rigid_fractionation_coefficient(...)
```

The state reports `chi_l`, `I_l`, `c_lambda`, population-shift coefficients,
the crossover interval, `C_w`, `chi_bar`, and `A_frac`.

## Verification gates

1. `I_l` matches the symmetric second derivative of the full WLC `log Qbar_l`.
2. `chi_l` and `S_l/S` increase with length and approach their stated limits.
3. The population-shift coefficients satisfy molecular mass conservation to
   roundoff and have exactly one sign crossover for a polydisperse support.
4. `C_w` is positive over the reproduction cases.
5. The finite sums converge to equations (7)-(9).
6. Re-solving the full WLC mass constraint at `+w` and `-w` reproduces the
   symmetric quadratic mean-length coefficient.
7. The checker uses no fitted coefficients and exits nonzero on any failed
   identity.

## Claim boundary

Passing these gates proves a weak-order, fixed-molecular-density fractionation
law and the physical reason for long-chain enrichment.  It does not yet give
the full coexistence ratio `<l>_N/<l>_I`, because the latter also contains the
two-phase density difference and finite-amplitude nonlinear fields.
