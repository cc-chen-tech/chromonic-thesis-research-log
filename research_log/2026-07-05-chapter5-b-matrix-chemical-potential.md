# Chapter 5 B-Matrix Chemical Potential

## Question

The scalar kernel excess

```text
f_ex = a rho_a^2 H_excl^2
```

uses the same Onsager contraction as the Chapter 5 self-consistent field, but
its chemical-potential derivative is still a constant shift across all lengths.
The true length-resolved excluded-volume derivative should come from

```text
A = sum_l,m rho_l rho_m B_lm[f],
```

where

```text
B_lm[f] =
  l m integral integral
    f_l(Omega) f_m(Omega') K(Omega,Omega') dOmega dOmega'.
```

## Diagnostic

`diagnose_chapter5_single_phase_free_energy()` now exposes:

```text
onsager_b_matrix
```

and verifies the contraction identity

```text
p^T B p = H_excl^2.
```

This connects the old scalar `H_excl^2` diagnostic to the length-resolved
matrix needed for coexistence chemical potentials.

## Phase-State Term

The current length-resolved kernel scaffold is

```text
beta f_B =
  a rho^T B rho.
```

With the ODFs held fixed by the envelope theorem, its derivative is

```text
beta mu_B,l =
  2 a sum_m rho_m B_lm.
```

The pressure is still computed from the same Legendre transform:

```text
beta Pi_B =
  sum_l rho_l beta mu_B,l - beta f_B
  = a rho^T B rho.
```

## Code Change

`chapter5_coexistence_phase_state()` now accepts:

```text
length_resolved_kernel_excess_coefficient
```

and uses `onsager_b_matrix` to add a length-dependent chemical-potential
vector. `evaluate_chapter5_low_order_density_fraction_residual()` routes this
coefficient through the phase states so the residual projection sees the true
length dependence.

## Verification

```bash
python3 -W error::RuntimeWarning -m pytest \
  tests/test_chapter5_residual.py \
  -k 'exposes_onsager_b_matrix or length_resolved_kernel_excess_uses_b_matrix_derivative or low_order_density_fraction_residual_adds_length_resolved_kernel_excess'
```

Result:

```text
3 passed, 24 deselected
```

## Boundary

This is the first implementation that exposes the actual length-resolved
Onsager excluded-volume derivative for the Chapter 5 coexistence residual.

It is still not the final binodal because it holds `B_lm[f]` fixed when
differentiating and does not yet include a Parsons-Lee density factor
`G(phi)` or its `G'(phi)` contribution. The next missing term is therefore

```text
f_ex = (d/2) G(phi) rho^T B rho

mu_l =
  d G(phi) sum_m rho_m B_lm
  + (d/2) G'(phi) v_l rho^T B rho.
```
