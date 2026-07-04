# Chapter 5 P2 Linearization of the Coupled Residual

## Question

The previous kernel note identified the bare angular eigenmode:

```text
Kbar[P_2] = -pi / 32 P_2
```

This note applies that fact to Lu's actual Chapter 5 single-phase Onsager
closure, where the field `H(mu)` is coupled to a polydisperse aggregate length
distribution and to `lambda_1`.

The target is not a one-species Onsager threshold. The target is the first
linearized form of the thesis residual:

```text
R(mu) = H(mu) - T[H, lambda_1](mu)
R_lambda = -beta J + d rho H_excl^2 + log(sum_l A_l)
```

## Conventions

Use the half-range apolar ODF convention already used in the code:

```text
mu in [0, 1]
integral_0^1 f(mu) dmu = 1
Kbar[1] = k0 = pi / 4
Kbar[P_2] = k2 P_2,  k2 = -pi / 32
```

Write:

```text
a = 2 d rho
B_l = exp[-beta lambda_1 l - a l H_0]
S_n = sum_l l^n B_l
m_n = S_n / S_0
```

Here `H_0` is the constant isotropic field.

## Isotropic Branch

For a constant field `H(mu) = H_0`,

```text
Z_l = exp[-a l H_0]
```

and the field update becomes:

```text
T_0 = k0 * S_1 / S_0
```

Therefore the isotropic field must satisfy:

```text
H_0 = k0 m_1
```

The scalar excluded-volume term reduces to:

```text
H_excl^2 = H_0 m_1 = k0 m_1^2
```

so the scalar normalization residual on the isotropic branch is:

```text
0 = -beta J + d rho k0 m_1^2 + log S_0
```

The combination that actually appears in `B_l` is:

```text
alpha = beta lambda_1 + a H_0
B_l = exp[-alpha l]
```

Thus the isotropic branch can be parameterized by `alpha`, with `lambda_1`
recovered only after `H_0` is known:

```text
beta lambda_1 = alpha - a H_0
```

## P2 Perturbation

Perturb the field by:

```text
H(mu) = H_0 + epsilon h_2 P_2(mu)
lambda_1 = lambda_1,0 + epsilon lambda_2 + ...
```

Because:

```text
integral_0^1 P_2(mu) dmu = 0
```

the orientational partition factor has no first-order change:

```text
Z_l[H_0 + epsilon h_2 P_2]
  = exp[-a l H_0] + O(epsilon^2)
```

The scalar excluded-volume term also has no first-order `P_2` contribution:

```text
H_excl^2 = H_0 m_1 + O(epsilon^2)
```

Therefore `R_lambda` does not constrain the `P_2` amplitude at first order.
The scalar `lambda_1` shift belongs to the uniform mode, not to the leading
nematic `P_2` mode.

## Field Residual in the P2 Channel

The field update is:

```text
T(mu)
  = [sum_l l B_l Kbar[exp[-a l epsilon h_2 P_2]](mu)]
    / [sum_l B_l + O(epsilon^2)]
```

Using:

```text
exp[-a l epsilon h_2 P_2] = 1 - a l epsilon h_2 P_2 + O(epsilon^2)
Kbar[P_2] = k2 P_2
```

the `P_2` part of the field update is:

```text
T_2 P_2
  = [-a k2 h_2 S_2 / S_0] P_2
```

Since `k2 = -pi / 32`,

```text
T_2 = a pi / 32 * m_2 * h_2
```

The `P_2` part of the residual is therefore:

```text
R_2 = [1 - a pi / 32 * m_2] h_2
```

The definition-consistent single-phase bifurcation condition is:

```text
a pi / 32 * m_2 = 1
```

or, using `a = 2 d rho`,

```text
d rho pi / 16 * m_2 = 1
```

with:

```text
m_2 = sum_l l^2 exp[-alpha l] / sum_l exp[-alpha l]
```

evaluated on the isotropic branch.

## Why the l Factor Matters

The result depends on `m_2`, not `m_1`, because the definition of the Onsager
field contains the rod length multiplying the aggregate population:

```text
H = sum_l (n_l / N_m) l integral f_l k
```

and the perturbation of the Boltzmann factor contributes another factor of
`l`. If the Section 5.4 printed quotient is used without the numerator `l`,
the same calculation would incorrectly produce an `m_1` threshold. Section 5.5
and the field definition both support the `m_2` version.

## Interpretation

This is a real step beyond the bare-kernel statement:

```text
bare kernel:       P_2 is the leading nematic eigenmode
Chapter 5 model:   P_2 gain is amplified by aggregate length moment m_2
```

The physical implication is direct. Longer and broader aggregate distributions
increase `m_2`, so they lower the density/excluded-volume scale required for a
nematic instability. This is the first analytic bridge between the thesis's
self-assembly length distribution and the onset of orientational order.

This still does not solve the full nonlinear nematic phase. It gives the
isotropic-branch linear instability condition. The nonlinear post-bifurcation
solution still requires solving the finite residual for `H(mu)` and
`lambda_1`.

## Next Step

The next P1 step is to turn this analytic condition into a small numerical
check:

```text
given beta, J, d rho, Lmax:
  solve isotropic alpha from
    -beta J + d rho k0 m_1(alpha)^2 + log S_0(alpha) = 0
  compute gain = d rho pi / 16 * m_2(alpha)
  classify isotropic branch as stable/unstable in the P_2 channel
```

Only after that check should we move to the nonlinear `H(mu), lambda_1` solver.
