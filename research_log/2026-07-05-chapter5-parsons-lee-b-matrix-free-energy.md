# Chapter 5 Parsons-Lee B-Matrix Free Energy

## Question

The previous step exposed the length-resolved Onsager matrix

```text
B_lm[f]
```

and added the direct derivative of

```text
f_B = a rho^T B rho.
```

The next finite-density closure is the Parsons-Lee form:

```text
beta f_PL =
  (d / 2) G(phi) rho^T B rho.
```

This matters because the density derivative has two pieces: the direct
length-resolved `B rho` term and the packing-fraction derivative of `G(phi)`.

## Implemented Formula

With

```text
phi = sum_l rho_l v_l
v_l = packing_length_scale * l
A = rho^T B rho
G(phi) = (1 - 3 phi / 4) / (1 - phi)^2,
```

the phase-state free-energy contribution is

```text
beta f_PL = (d / 2) G(phi) A.
```

The length-resolved chemical-potential shift is

```text
beta mu_PL,l =
  d G(phi) sum_m B_lm rho_m
  + (d / 2) G'(phi) v_l A.
```

Pressure remains a Legendre transform:

```text
beta Pi_PL =
  sum_l rho_l beta mu_PL,l - beta f_PL.
```

For linear packing volume `phi = sum_l rho_l v_l`, this equals

```text
beta Pi_PL =
  (d / 2) A [G(phi) + phi G'(phi)].
```

## Code Change

`chapter5_coexistence_phase_state()` now accepts:

```text
parsons_lee_excluded_volume_coefficient
parsons_lee_packing_length_scale
```

and exposes:

```text
parsons_lee_packing_fraction
parsons_lee_excluded_volume_free_energy_density
```

`evaluate_chapter5_low_order_density_fraction_residual()` routes the same
parameters through both phases and records the isotropic/nematic packing
fractions.

## Verification

```bash
python3 -W error::RuntimeWarning -m pytest \
  tests/test_chapter5_residual.py \
  -k 'parsons_lee_kernel_excess_includes_gprime_derivative or low_order_density_fraction_residual_adds_parsons_lee_kernel_excess'
```

Result:

```text
2 passed, 27 deselected
```

## Boundary

This is the first phase-state term with the full finite-density structure:

```text
G(phi) direct term + G'(phi) density derivative.
```

It is still not a final I-N binodal. It uses the ODFs from existing
single-phase branch diagnostics and then evaluates coexistence residuals. The
next step is to solve the coexistence root with this term enabled and then
check whether the length-resolved residual, pressure equality, and lever rule
can be satisfied simultaneously.
