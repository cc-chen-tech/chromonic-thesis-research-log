# Chapter 6 WLC Low Tensor Design

## Objective

Compute the derivative tensor of the finite fixed-density susceptibility in
the interaction-energy coordinates used by the Sobolev contraction theorem.
Use it to quantify the outward remainder allowance without promoting a
finite-difference diagnostic to a continuum certificate.

## Fixed-mass coordinates

Let `A=diag(a_l)` be the positive interaction weight matrix and define

```text
x = A^(-1/2) (h-h_*).
```

For each `x`, solve the molecular mass equation exactly for `lambda(x)`.  The
whitened fixed-density response is

```text
B(x) = A^(-1/2) T'_M(h_*+A^(1/2)x,lambda(x)) A^(1/2).
```

The finite third derivative tensor is represented by symmetric matrix slices

```text
C_k = partial B/partial x_k at x=0.                 (1)
```

For every computed tensor,

```text
||sum_k x_k C_k||_2
 <= ||x||_2 [sum_k ||C_k||_2^2]^(1/2).             (2)
```

Equation (2) is an exact matrix inequality for the returned finite tensor.  It
is not an outward derivative enclosure because central-difference truncation,
roundoff, finite modal cutoff, and variation of `C` over the ball remain.

## Numerical diagnostic

At the authoritative `L60` source use interaction-coordinate steps

```text
3e-4, 1e-4, 3e-5
```

and response-Jacobian steps

```text
3e-6, 1e-6.
```

At every positive and negative tensor perturbation:

1. solve the mass equation to relative residual below `1e-12`;
2. build the full residual Jacobian;
3. eliminate `lambda` by the Schur complement;
4. whiten with the same interaction weights;
5. symmetrize each response before differencing.

Report every slice operator norm, the Frobenius norm, the bound in (2), step
spread, tensor permutation defect, and maximum mass residual.

## Remainder target

For one Sobolev target with energy radius `R_E` and available low-response
variation budget `V_allow`, define

```text
V_linear = ||C||_slice R_E,
V_remainder = V_allow - V_linear.                  (3)
```

A positive `V_remainder` is the exact amount that a later outward proof may
spend on tensor variation, finite-difference truncation, arithmetic, and modal
tail transfer.  It is not itself a certificate.

## Interfaces

Create `src/chromonic/chapter6_wlc_low_tensor.py` with:

- `Chapter6WLCFixedMassResponseTensor`;
- `Chapter6WLCLowTensorRemainderTarget`;
- `evaluate_chapter6_wlc_fixed_mass_response_tensor(...)`;
- `evaluate_chapter6_wlc_low_tensor_remainder_target(...)`.

Create `tests/test_chapter6_wlc_low_tensor.py`,
`scripts/check_chapter6_wlc_low_tensor.py`, and
`research_log/2026-07-18-chapter6-wlc-low-tensor.md`.

## Claim boundary

The package may establish only a stable finite tensor diagnostic and a
positive numerical remainder allowance.  It must retain

```text
finite_low_tensor_certified=0
finite_low_block_certified=0
low_projection_certified=0
source_specific_p2_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

The next package must replace step spread by an outward truncation/roundoff
bound and control the omitted tensor directions and tensor variation over the
whole ball.
