# Chapter 5 Onsager Equations: Theory-First Closure

## Scope

This note resets the immediate work from peripheral data plumbing back to the
core thesis problem in Chapter 5. The target is the Onsager volume-exclusion
formulation in Sections 5.4 and 5.5 of Zijun Lu's thesis.

The thesis leaves two explicit questions in Sections 5.4.5 and 5.5.3:

```text
What is the eigenvalue and eigenfunction of the operator Ghat_theta?
How does one solve the self-consistent equation for H(theta) and lambda_1?
```

The first question is partly analytic. The second is not a single linear
eigenproblem; after the length distribution is included, it becomes a nonlinear
fixed-point/root problem.

## Single-Phase Onsager Model

For the no-coexistence Onsager model in Section 5.4, the thesis uses:

```text
k(Omega, Omega') = |sin gamma|
H(theta) = G(theta) / N_m
a = 2 d rho
```

Given `H(theta)` and `lambda_1`, the orientational distribution and length
partition factor are:

```text
f_l(theta) = exp[-a l H(theta)] / Z_l[H]

Z_l[H] = integral_0^1 exp[-a l H(theta)] d cos(theta)
```

The aggregate length distribution is:

```text
n_l / N_m
  = exp[-beta (J + lambda_1 l)] exp[d rho H_excl^2] Z_l[H]
```

where:

```text
H_excl^2 = Ghat_theta Ghat_theta' k(Omega, Omega') / N_m^2
```

The aggregate-number normalization gives one scalar equation:

```text
exp[-beta J + d rho H_excl^2]
  * sum_l exp[-beta lambda_1 l] Z_l[H]
  = 1
```

The field self-consistency can be written without the common prefactor:

```text
H(Omega)
  = [sum_l l exp[-beta lambda_1 l]
       integral k(Omega, Omega') exp[-a l H(Omega')] dOmega']
    / [sum_l exp[-beta lambda_1 l] Z_l[H]]
```

This is the finite object that has to be solved.

Normalization audit: the final quotient printed in Section 5.4 appears to omit
the prefactor `l` in the numerator, but the definition
`H = sum_l (n_l / N_m) l integral f_l k` requires it. Section 5.5 keeps the
same `l` factor in the I-N coexistence field equation. The finite system below
therefore keeps `l`; the omitted-`l` version should be treated as a thesis-text
variant to verify, not as the default closure.

## What the Ghat Eigenproblem Really Means

If the length distribution and Boltzmann reweighting are ignored, `Ghat_theta`
is the Onsager kernel operator:

```text
(K q)(Omega) = integral |sin gamma(Omega, Omega')| q(Omega') dOmega'
```

Because `|sin gamma|` depends only on the relative angle, `K` is rotationally
invariant. On the full sphere its eigenfunctions are spherical harmonics. Under
the uniaxial ansatz, this reduces to Legendre modes `P_n(cos theta)`.

So the analytic answer is:

```text
linear operator eigenbasis: Legendre/spherical-harmonic modes
nematic instability channel: P_2(cos theta)
```

But this does not solve the thesis model at finite nematic order, because the
actual unknown is not `K q = eta q`. The source entering `K` is:

```text
q_l(Omega') = exp[-a l H(Omega')]
```

and the full field is a length-weighted nonlinear mixture over all `l`, with
`lambda_1` also determined by normalization. Therefore the eigenbasis helps with
linear stability and reduced-basis approximations, but the full problem remains
a nonlinear self-consistent equation.

## Closed Finite System

Use a finite length cutoff and an axisymmetric angular quadrature:

```text
l = 1, ..., Lmax
mu_i = cos(theta_i), i = 1, ..., M
weights w_i on mu in [0, 1]
K_ij = azimuth-averaged Onsager kernel K(mu_i, mu_j)
unknowns: h_i = H(mu_i), lambda_1
```

For a trial `(h, lambda_1)`:

```text
Z_l = sum_i w_i exp[-a l h_i]
f_li = exp[-a l h_i] / Z_l
A_l = exp[-beta lambda_1 l] Z_l
```

The discrete field update is:

```text
T_i(h, lambda_1)
  = [sum_l l exp[-beta lambda_1 l] sum_j w_j K_ij exp[-a l h_j]]
    / [sum_l A_l]
```

The field residual is:

```text
R_i = h_i - T_i(h, lambda_1)
```

A consistent scalar exclusion term can be reconstructed from the normalized
aggregate weights:

```text
p_l = A_l / sum_m A_m
H_excl^2 = sum_l p_l l sum_i w_i f_li h_i
```

The scalar normalization residual is:

```text
R_lambda = -beta J + d rho H_excl^2 + log(sum_l A_l)
```

The closed finite problem is therefore:

```text
R_i = 0 for i = 1, ..., M
R_lambda = 0
```

This is the clean numerical version of the Section 5.4 remaining question. It
can be solved by damped fixed-point iteration, Anderson acceleration, or a
Newton-Krylov method. A Legendre basis can reduce `M`, but it should be treated
as a basis truncation of the same nonlinear system, not as a solved eigenvalue
problem.

## I-N Coexistence Extension

Section 5.5 introduces two length distributions:

```text
n_Iso,l / N_m = exp[-beta (J + lambda_1 l)]

n_Nem,l / N_m
  = exp[-beta (J + lambda_1 l)] exp[d rho H_excl^2] Z_l[H]
```

and the combined normalization:

```text
exp[-beta J] sum_l exp[-beta lambda_1 l]
  * (1 + exp[d rho H_excl^2] Z_l[H])
  = 1
```

The nematic field equation has the same nonlinear kernel structure, but the
normalization denominator is the nematic aggregate count rather than the total
aggregate count.

This suggests a second finite problem:

```text
unknowns: h_i, lambda_1, and a phase-composition variable or density variable
targets:
  1. nematic H fixed point,
  2. combined molecular conservation,
  3. equality of chemical potentials across phases,
  4. equality of osmotic pressure across phases.
```

The thesis writes down `n_Iso,l` and `n_Nem,l`, but the remaining theoretical
work is to decide whether the shared `lambda_1` formulation already enforces
chemical-potential equality or whether separate phase densities/volumes must be
introduced explicitly before pressure equality can be imposed.

## Immediate Next Steps

1. Derive the azimuth-averaged kernel `K(mu, mu')` from
   `k(Omega, Omega') = |sin gamma|` and verify it is self-adjoint under the
   quadrature weights.
2. Linearize the single-phase fixed point around the isotropic state and show
   that the leading nematic channel is the `P_2` mode.
3. Write the residual vector above as a mathematical object first, then map it
   to code only after the signs and normalizations are checked.
4. Revisit Section 5.5 with thermodynamic coexistence conditions:
   chemical-potential equality, pressure equality, and global molecule
   conservation.

## Current Conclusion

The `Ghat_theta` question has a useful analytic component: the Onsager kernel's
linear eigenfunctions are the rotational harmonics, with `P_2` as the nematic
channel. However, Lu's full Chapter 5 Onsager aggregation model is not solved by
that eigenbasis alone. The real closure is the nonlinear finite system
`(H(mu_i), lambda_1)` above, followed by a separate I-N coexistence root problem.
