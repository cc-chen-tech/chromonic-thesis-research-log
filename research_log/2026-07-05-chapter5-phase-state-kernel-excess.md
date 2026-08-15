# Chapter 5 Phase-State Kernel Excess

## Question

The previous phase-state excess term used the scalar diagnostic

```text
S^2 rho_a^2.
```

That is useful for checking phase-structured thermodynamic consistency, but it
is not the Onsager kernel itself. The next step is to use the Chapter 5 kernel
contraction already computed by the self-consistent residual:

```text
H_excl^2 =
  sum_l,m p_l p_m l m
    integral integral f_l(Omega) f_m(Omega')
    K(Omega,Omega') dOmega dOmega'.
```

This is the normalized `B_lm[f]` contraction. For aggregate density `rho_a`,
the corresponding density-level quadratic scalar is

```text
rho_a^2 H_excl^2.
```

## Free-Energy Term

The new phase-state scaffold is

```text
beta f_kernel-ex =
  a rho_a^2 H_excl^2.
```

Under the same envelope-style approximation used for the current phase-state
scaffolds, `H_excl^2` is held fixed when differentiating with respect to
`rho_l`. This gives

```text
beta mu_kernel-ex,l =
  2 a rho_a H_excl^2

beta Pi_kernel-ex =
  a rho_a^2 H_excl^2.
```

## Code Change

`chapter5_coexistence_phase_state()` now accepts:

```text
kernel_excess_quadratic_coefficient
```

and exposes:

```text
kernel_excess_quadratic_coefficient
kernel_excess_free_energy_density
```

`evaluate_chapter5_low_order_density_fraction_residual()` routes this parameter
through the phase state, so pressure and chemical-potential shifts come from
the same free-energy contribution.

## Verification

```bash
python3 -W error::RuntimeWarning -m pytest \
  tests/test_chapter5_residual.py \
  -k 'kernel_excess_uses_onsager_h_excl_scalar or low_order_density_fraction_residual_adds_kernel_excess'
```

Result:

```text
2 passed, 22 deselected
```

## Boundary

This is closer to Chapter 5 Onsager than the `S^2` scaffold because it uses the
actual self-consistent kernel contraction. It is still not the full
length-resolved Parsons-Lee/Onsager chemical potential because the derivative
of

```text
A = sum_l,m rho_l rho_m B_lm[f]
```

with respect to each `rho_l` is not yet evaluated as

```text
2 sum_m rho_m B_lm[f].
```

The next implementation target is therefore the full `B_lm` vector/matrix
diagnostic, not another scalar excess term.
