# Chapter 4 Hessian Check Across Chapter 3 Isotropic Baselines

## Question

Chapter 4 argues that the isotropic free-energy second-derivative structure is
the same for the Chapter 3.1, 3.2, and 3.3 formulations. The bordered-Hessian
block depends on the aggregate counts and the single molecule-number constraint,
not on whether the Chapter 3 partition factor came from stacking only,
translation energy, or translation plus rotation energy.

This note checks that claim numerically for the same finite cutoff.

## Setup

Parameters:

```text
N = 1000
beta = 1
J = 1.4
Lmax = 10
translation theta = 0.1
rotation theta = 0.01
rotation gamma = 0.5
```

For each baseline, compute the finite Chapter 3 aggregate distribution, then
construct the Chapter 4 bordered Hessian:

```text
H_ij = k_B T (delta_ij / n_j - 1 / N_m)
constraint row = l_j
```

The tested minimum evidence is:

```text
leading bordered minors from order 3 onward are negative
H restricted to sum_l l delta n_l = 0 has positive eigenvalues
```

## Result

Command:

```bash
PYTHONPATH=src python3 scripts/check_chapter4_hessian.py
```

Output:

```text
model        is_minimum    H3               H_full           min_tangent_eigenvalue  max_tangent_eigenvalue
stack        True          -9.86521689e-02  -1.87889444e-10  1.57453717e-02          1.01309630e-01
translation  True          -1.38506014e+00  -2.88492048e-08  4.87214593e-02          3.09381251e-01
rotation     True          -2.55989735e+01  -8.55701839e-05  4.15672874e-02          5.70109370e+00
```

All three finite baselines satisfy the same Chapter 4 one-constraint minimum
criterion at this parameter point.

## Interpretation

This closes a small but useful consistency gap before moving to the nematic
problem. The isotropic baseline now has executable checks for:

- Chapter 3.1-3.3 finite length distributions.
- Chapter 3 reduced-free-energy derivative identities.
- Chapter 4 second-derivative minimum structure across all three isotropic
  baselines.

It does not yet solve the Chapter 5 Onsager nematic self-consistency problem or
the I-N coexistence problem. Those remain the next layers.
